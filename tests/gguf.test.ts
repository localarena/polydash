import test from "node:test";
import assert from "node:assert/strict";
import {
  extractGgufQuantization,
  groupGgufShards,
  isAuxiliaryGgufBasename,
  normalizeGgufFilename,
  parseGgufArtifact,
  validateGgufShardSet,
} from "../shared/gguf.ts";
import { extractComparisonQuantization } from "../shared/comparisons.ts";

test("normalizeGgufFilename strips paths, outer quotes, .gguf extension, and shard suffixes", () => {
  assert.equal(
    normalizeGgufFilename("/mnt/models/Qwen3-32B-Q4_K_M.gguf"),
    "Qwen3-32B-Q4_K_M",
  );
  assert.equal(
    normalizeGgufFilename('"/mnt/models/DeepSeek-R1-UD-Q4_K_XL-00001-of-00004.gguf"'),
    "DeepSeek-R1-UD-Q4_K_XL",
  );
  assert.equal(
    normalizeGgufFilename("C:\\models\\Llama-3.3-70B.00002-of-00003.GGUF"),
    "Llama-3.3-70B",
  );
  assert.equal(normalizeGgufFilename("model.safetensors"), null);
  assert.equal(normalizeGgufFilename(".gguf"), null);
  assert.equal(normalizeGgufFilename(""), null);
});

test("isAuxiliaryGgufBasename separates mmproj, draft, dflash, cvec, steering, tokenizer, and lora artifacts", () => {
  const auxNames = [
    "mmproj-Qwen3-VL-F16.gguf",
    "Qwen3-VL-mmproj-F16.gguf",
    "draft-Llama-3.2-1B-Q4_0.gguf",
    "Qwen3-draft-Q8_0.gguf",
    "dflash-drafter-Q8_0.gguf",
    "Qwen4-dflash-Q8_0.gguf",
    "cvec-honesty.gguf",
    "steering-vector-v1.gguf",
    "control-vector-joy.gguf",
    "tokenizer-model.gguf",
    "lora-coding-f16.gguf",
    "Llama-3-8B-lora-f16.gguf",
    "adapter_model.gguf",
  ];
  for (const name of auxNames) {
    assert.equal(
      isAuxiliaryGgufBasename(name),
      true,
      `Expected auxiliary=true for ${name}`,
    );
  }

  const primaryNames = [
    "Qwen4-35B-A3B-FROST3.5.gguf",
    "DeepSeek-R1-UD-Q4_K_XL-00001-of-00004.gguf",
    "Llama-3.3-70B-Instruct-Q4_K_M.gguf",
    "Gemma-4-26B-A4B-IT-IQ4_XS.gguf",
  ];
  for (const name of primaryNames) {
    assert.equal(
      isAuxiliaryGgufBasename(name),
      false,
      `Expected auxiliary=false for ${name}`,
    );
  }
});

test("parseGgufArtifact extracts shard indices, quantization tokens, and canonical stems without altering comparison quant semantics", () => {
  const sharded = parseGgufArtifact(
    "DeepSeek-R1-UD-Q4_K_XL-00002-of-00005.gguf",
  );
  assert.ok(sharded);
  assert.equal(sharded.baseName, "DeepSeek-R1-UD-Q4_K_XL");
  assert.equal(sharded.canonicalStem, "DeepSeek-R1");
  assert.equal(sharded.quantization, "UD-Q4_K_XL");
  assert.equal(sharded.auxiliary, false);
  assert.equal(sharded.shardIndex, 2);
  assert.equal(sharded.shardTotal, 5);

  const frost = parseGgufArtifact("Qwen4-35B-A3B-FROST3.5.gguf");
  assert.ok(frost);
  assert.equal(frost.quantization, "FROST3.5");
  assert.equal(frost.canonicalStem, "Qwen4-35B-A3B");
  assert.equal(frost.shardIndex, null);
  assert.equal(frost.shardTotal, null);

  const mmproj = parseGgufArtifact("mmproj-Qwen3-VL-F16.gguf");
  assert.ok(mmproj);
  assert.equal(mmproj.auxiliary, true);
  assert.equal(mmproj.quantization, "F16");

  // Verify shared/comparisons.ts extractComparisonQuantization cohort semantics remain intact
  assert.equal(
    extractComparisonQuantization({ extra: {} }, "Qwen3-32B-Q4_K_M"),
    "Q4_K_M",
  );
  assert.equal(
    extractComparisonQuantization({ extra: {} }, "Qwen4-35B-A3B-FROST3.5"),
    "unknown",
  );
  assert.equal(extractGgufQuantization("Qwen4-35B-A3B-FROST3.5"), "FROST3.5");
});

test("validateGgufShardSet and groupGgufShards validate completeness, detect missing shards, dedupe hardlinks, and keep aux distinct", () => {
  const completeCheck = validateGgufShardSet([3, 1, 2, 4], 4);
  assert.equal(completeCheck.complete, true);
  assert.deepEqual(completeCheck.missingShards, []);
  assert.deepEqual(completeCheck.observedShards, [1, 2, 3, 4]);

  const missingCheck = validateGgufShardSet([1, 4], 4);
  assert.equal(missingCheck.complete, false);
  assert.deepEqual(missingCheck.missingShards, [2, 3]);

  const grouped = groupGgufShards([
    {
      filename: "Qwen3-72B-Q4_K_M-00001-of-00003.gguf",
      logicalBytes: 15_000_000_000,
      allocatedBytes: 15_000_000_000,
      devIno: "1:101",
    },
    {
      filename: "Qwen3-72B-Q4_K_M-00002-of-00003.gguf",
      logicalBytes: 15_000_000_000,
      allocatedBytes: 15_000_000_000,
      devIno: "1:102",
    },
    // Hardlink duplicate of shard 2 should not double-count bytes
    {
      filename: "Qwen3-72B-Q4_K_M-00002-of-00003.gguf",
      logicalBytes: 15_000_000_000,
      allocatedBytes: 15_000_000_000,
      devIno: "1:102",
    },
    {
      filename: "Qwen3-72B-Q4_K_M-00003-of-00003.gguf",
      logicalBytes: 12_000_000_000,
      allocatedBytes: 12_000_000_000,
      devIno: "1:103",
    },
    // Incomplete 4-shard model missing shards 2 & 3
    {
      filename: "DeepSeek-V3-IQ4_XS-00001-of-00004.gguf",
      logicalBytes: 20_000_000_000,
      allocatedBytes: 20_000_000_000,
      devIno: "1:201",
    },
    {
      filename: "DeepSeek-V3-IQ4_XS-00004-of-00004.gguf",
      logicalBytes: 18_000_000_000,
      allocatedBytes: 18_000_000_000,
      devIno: "1:204",
    },
    // Auxiliary mmproj in same directory stays separate
    {
      filename: "mmproj-Qwen3-VL-F16.gguf",
      logicalBytes: 1_200_000_000,
      allocatedBytes: 1_200_000_000,
      devIno: "1:301",
    },
  ]);

  assert.equal(grouped.length, 3);

  const qwen = grouped.find((g) => g.baseName === "Qwen3-72B-Q4_K_M");
  assert.ok(qwen);
  assert.equal(qwen.complete, true);
  assert.deepEqual(qwen.missingShards, []);
  assert.equal(qwen.shardCount, 3);
  assert.equal(qwen.logicalBytes, 42_000_000_000);
  assert.equal(qwen.allocatedBytes, 42_000_000_000);
  assert.equal(qwen.quantization, "Q4_K_M");
  assert.equal(qwen.auxiliary, false);

  const ds = grouped.find((g) => g.baseName === "DeepSeek-V3-IQ4_XS");
  assert.ok(ds);
  assert.equal(ds.complete, false);
  assert.deepEqual(ds.missingShards, [2, 3]);
  assert.equal(ds.shardCount, 4);
  assert.equal(ds.logicalBytes, 38_000_000_000);
  assert.equal(ds.quantization, "IQ4_XS");

  const mmproj = grouped.find((g) => g.baseName === "mmproj-Qwen3-VL-F16");
  assert.ok(mmproj);
  assert.equal(mmproj.auxiliary, true);
  assert.equal(mmproj.complete, true);
  assert.equal(mmproj.shardCount, 1);
});
