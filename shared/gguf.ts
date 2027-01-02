/**
 * Shared GGUF filename parsing, auxiliary artifact detection, quantization
 * extraction, and multi-shard completeness validation.
 *
 * Pure module with zero Node-only imports so both server collectors/probes and
 * frontend views can share identical GGUF parsing semantics.
 */

export interface ParsedGgufArtifact {
  /** Original sanitized basename (e.g. `Qwen3-32B-Q4_K_M-00001-of-00004.gguf`). */
  basename: string;
  /** Normalized model name without `.gguf` extension or multi-part shard suffix. */
  baseName: string;
  /** Canonical base model stem with trailing/embedded quantization token removed (for family matching). */
  canonicalStem: string;
  /** Extracted quantization token if present (e.g. `Q4_K_M`, `UD-Q4_K_XL`, `IQ4_XS`, `F16`, `FROST3.5`), else `null`. */
  quantization: string | null;
  /** True for non-primary auxiliary artifacts (`mmproj`, `draft`, `dflash`, `cvec`, `lora`, etc.). */
  auxiliary: boolean;
  /** 1-based shard index when filename has `-00001-of-00004.gguf`, else `null`. */
  shardIndex: number | null;
  /** Declared total shard count when filename has `-00001-of-00004.gguf`, else `null`. */
  shardTotal: number | null;
}

export interface GgufShardFileInput {
  /** Filename or relative path ending in `.gguf`. */
  filename: string;
  /** Logical file size in bytes (`>= 0`). */
  logicalBytes: number;
  /** On-disk allocated bytes (e.g. `blocks * 512`), or `null` if unknown. */
  allocatedBytes?: number | null;
  /** Optional `dev:ino` string for hardlink deduplication. */
  devIno?: string | null;
  /** Optional cryptographic content digest (e.g. `sha256:...`). */
  contentDigest?: string | null;
  /** Optional grouping prefix (e.g. relative parent directory) to keep distinct folders separate. */
  groupPrefix?: string;
}

export interface GroupedGgufArtifact {
  /** Grouping prefix (empty string if none). */
  groupPrefix: string;
  /** Normalized GGUF model name (without `.gguf` or shard suffix). */
  baseName: string;
  /** Canonical base stem without quantization token. */
  canonicalStem: string;
  /** Extracted quantization token if present, else `null`. */
  quantization: string | null;
  /** True if auxiliary (`mmproj`, `draft`, `dflash`, `cvec`, `lora`, etc.). */
  auxiliary: boolean;
  /** Total logical bytes across unique observed shard files. */
  logicalBytes: number;
  /** Total allocated bytes across unique observed shard files, or `null` if any shard lacked allocated bytes. */
  allocatedBytes: number | null;
  /** Declared shard total for multi-part sets, or `1` for single-file GGUFs. */
  shardCount: number;
  /** Sorted 1-based shard indices observed (`[1]` for single-file GGUFs). */
  observedShards: number[];
  /** True when single-file OR every shard `1..shardTotal` is present without gaps/overflow. */
  complete: boolean;
  /** Missing 1-based shard indices when incomplete (empty array when complete). */
  missingShards: number[];
  /** Content digest when single-file with known digest, else `null`. */
  contentDigest: string | null;
}

const SHARD_SUFFIX_RE = /[-.](\d{3,6})-of-(\d{3,6})$/i;

const AUXILIARY_PREFIX_RE =
  /^(?:mmproj|draft|dflash|cvec|steering|control[-_]?vector|tokenizer|lora|adapter)(?:$|[-_.0-9])/i;

const AUXILIARY_EMBEDDED_RE =
  /(?:^|[-_.])(?:mmproj|draft|dflash|cvec|control[-_]?vector|lora)(?:$|[-_.0-9])/i;

const GGUF_QUANT_TOKEN_RE =
  /(?:^|[-_.])(UD-I?Q[1-8]_[0-9A-Z]+(?:_[A-Z0-9]+)?|I?Q[1-8]_[0-9A-Z]+(?:_[A-Z0-9]+)?|TQ[12]_[0-9A-Z]+|FROST\d+(?:\.\d+)?|NVFP4|MXFP4|MXFP8|FP8(?:_E[45]M[23])?|FP4(?:_E2M1)?|BF16|FP16|FP32|F16|F32|INT8|INT4|W4A16|W8A8|W4A8|[23468]bit)(?=$|[-_.])/i;

function stripOuterQuotes(s: string): string {
  return s.replace(/^['"]+|['"]+$/g, "");
}

/**
 * Normalize a `.gguf` file path or basename by stripping outer quotes,
 * directory components, `.gguf` extension, and multi-part shard suffixes
 * (`-00001-of-00004`). Returns `null` if not a `.gguf` path or empty.
 */
export function normalizeGgufFilename(rawPath: string): string | null {
  const cleaned = stripOuterQuotes(rawPath.trim());
  if (!cleaned || !/\.gguf$/i.test(cleaned)) return null;
  const base = cleaned.split(/[\\/]/).pop() ?? "";
  const withoutExt = base.replace(/\.gguf$/i, "");
  const withoutShard = withoutExt.replace(/[-.]\d{3,6}-of-\d{3,6}$/i, "");
  const result = withoutShard.trim();
  return result.length > 0 ? result : null;
}

/**
 * Detect non-primary auxiliary GGUF artifacts such as multimodal projectors
 * (`mmproj`), speculative drafters (`draft`, `dflash`), control/steering
 * vectors (`cvec`, `steering`, `control-vector`), tokenizers, and adapters (`lora`, `adapter`).
 */
export function isAuxiliaryGgufBasename(name: string): boolean {
  const cleaned = stripOuterQuotes(name.trim()).split(/[\\/]/).pop() ?? "";
  const withoutExt = cleaned.replace(/\.gguf$/i, "").trim().toLowerCase();
  if (!withoutExt) return false;
  return (
    AUXILIARY_PREFIX_RE.test(withoutExt) ||
    AUXILIARY_EMBEDDED_RE.test(withoutExt)
  );
}

/**
 * Extract an explicit GGUF quantization token (e.g. `Q4_K_M`, `UD-Q4_K_XL`,
 * `IQ4_XS`, `F16`, `BF16`, `FROST3.5`) from a GGUF stem without modifying
 * `shared/comparisons.ts`'s cohort quantization semantics.
 */
export function extractGgufQuantization(stem: string): string | null {
  if (!stem || typeof stem !== "string") return null;
  const match = GGUF_QUANT_TOKEN_RE.exec(stem);
  if (!match || !match[1]) return null;
  const tok = match[1];
  return /^\d+bit$/i.test(tok) ? tok.toLowerCase() : tok.toUpperCase();
}

function stripGgufQuantizationFromStem(
  stem: string,
  quantization: string | null,
): string {
  if (!quantization) return stem;
  const escaped = quantization.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const stripped = stem
    .replace(new RegExp(`(?:^|[-_.])${escaped}(?=$|[-_.])`, "ig"), "")
    .replace(/[-_.]{2,}/g, "-")
    .replace(/^[-_.]+|[-_.]+$/g, "");
  return stripped.length > 0 ? stripped : stem;
}

/**
 * Parse a `.gguf` filename or path into normalized base name, canonical stem,
 * quantization token, auxiliary flag, and optional shard index/total.
 */
export function parseGgufArtifact(filename: string): ParsedGgufArtifact | null {
  const cleaned = stripOuterQuotes(filename.trim());
  if (!cleaned || !/\.gguf$/i.test(cleaned)) return null;
  const basename = cleaned.split(/[\\/]/).pop() ?? "";
  if (!basename || !/\.gguf$/i.test(basename)) return null;

  const withoutExt = basename.replace(/\.gguf$/i, "");
  let shardIndex: number | null = null;
  let shardTotal: number | null = null;
  let stem = withoutExt;

  const shardMatch = SHARD_SUFFIX_RE.exec(withoutExt);
  if (shardMatch) {
    const idx = Number.parseInt(shardMatch[1], 10);
    const total = Number.parseInt(shardMatch[2], 10);
    if (
      Number.isInteger(idx) &&
      Number.isInteger(total) &&
      idx >= 1 &&
      total >= 1 &&
      total <= 10_000
    ) {
      shardIndex = idx;
      shardTotal = total;
      stem = withoutExt.slice(0, shardMatch.index);
    }
  }

  const baseName = stem.trim();
  if (!baseName) return null;

  const auxiliary = isAuxiliaryGgufBasename(baseName);
  const quantization = extractGgufQuantization(baseName);
  const canonicalStem = stripGgufQuantizationFromStem(baseName, quantization);

  return {
    basename,
    baseName,
    canonicalStem,
    quantization,
    auxiliary,
    shardIndex,
    shardTotal,
  };
}

/**
 * Validate a set of observed 1-based shard indices against a declared total.
 */
export function validateGgufShardSet(
  observedIndices: readonly number[],
  declaredTotal: number | null,
): { complete: boolean; missingShards: number[]; observedShards: number[] } {
  const unique = Array.from(
    new Set(
      observedIndices.filter((n) => Number.isInteger(n) && n >= 1),
    ),
  ).sort((a, b) => a - b);

  if (declaredTotal === null) {
    return {
      complete: unique.length > 0,
      missingShards: [],
      observedShards: unique,
    };
  }

  if (!Number.isInteger(declaredTotal) || declaredTotal < 1 || declaredTotal > 10_000) {
    return {
      complete: false,
      missingShards: [],
      observedShards: unique,
    };
  }

  const seen = new Set(unique);
  const missingShards: number[] = [];
  for (let i = 1; i <= declaredTotal; i += 1) {
    if (!seen.has(i)) {
      missingShards.push(i);
    }
  }

  const hasOutOfRange = unique.some((n) => n > declaredTotal);
  return {
    complete: missingShards.length === 0 && !hasOutOfRange && unique.length === declaredTotal,
    missingShards,
    observedShards: unique,
  };
}

/**
 * Group individual `.gguf` file entries into logical artifacts:
 * - Multi-part shards (`-00001-of-00004.gguf` .. `-00004-of-00004.gguf`) merge into one artifact.
 * - Auxiliary files (`mmproj`, `draft`, `dflash`, `cvec`, `lora`, etc.) stay distinct (`auxiliary: true`).
 * - Hardlinks sharing the same `devIno` within a group are deduplicated.
 * - Incomplete shard sets report `complete: false` and exact `missingShards`.
 */
export function groupGgufShards(
  files: readonly GgufShardFileInput[],
): GroupedGgufArtifact[] {
  interface Bucket {
    groupPrefix: string;
    baseName: string;
    canonicalStem: string;
    quantization: string | null;
    auxiliary: boolean;
    declaredTotals: Set<number>;
    hasSingleFile: boolean;
    observedShardIndices: Set<number>;
    seenDevIno: Set<string>;
    logicalBytes: number;
    allocatedBytes: number;
    hasUnknownAllocated: boolean;
    fileCount: number;
    singleDigest: string | null;
  }

  const buckets = new Map<string, Bucket>();

  for (const file of files) {
    const parsed = parseGgufArtifact(file.filename);
    if (!parsed) continue;
    const prefix = file.groupPrefix ?? "";
    const key = `${prefix}\0${parsed.baseName.toLowerCase()}\0${parsed.auxiliary ? "aux" : "main"}`;

    let bucket = buckets.get(key);
    if (!bucket) {
      bucket = {
        groupPrefix: prefix,
        baseName: parsed.baseName,
        canonicalStem: parsed.canonicalStem,
        quantization: parsed.quantization,
        auxiliary: parsed.auxiliary,
        declaredTotals: new Set<number>(),
        hasSingleFile: false,
        observedShardIndices: new Set<number>(),
        seenDevIno: new Set<string>(),
        logicalBytes: 0,
        allocatedBytes: 0,
        hasUnknownAllocated: false,
        fileCount: 0,
        singleDigest: null,
      };
      buckets.set(key, bucket);
    }

    if (parsed.shardIndex !== null && parsed.shardTotal !== null) {
      bucket.declaredTotals.add(parsed.shardTotal);
      bucket.observedShardIndices.add(parsed.shardIndex);
    } else {
      bucket.hasSingleFile = true;
    }

    const devIno =
      typeof file.devIno === "string" && file.devIno.trim().length > 0
        ? file.devIno.trim()
        : null;
    const isDupHardlink = devIno !== null && bucket.seenDevIno.has(devIno);
    if (devIno !== null) {
      bucket.seenDevIno.add(devIno);
    }

    if (!isDupHardlink) {
      const logical =
        Number.isFinite(file.logicalBytes) && file.logicalBytes >= 0
          ? file.logicalBytes
          : 0;
      bucket.logicalBytes += logical;

      if (
        typeof file.allocatedBytes === "number" &&
        Number.isFinite(file.allocatedBytes) &&
        file.allocatedBytes >= 0
      ) {
        bucket.allocatedBytes += file.allocatedBytes;
      } else {
        bucket.hasUnknownAllocated = true;
      }
    }

    bucket.fileCount += 1;
    if (
      bucket.fileCount === 1 &&
      typeof file.contentDigest === "string" &&
      file.contentDigest.trim().length > 0
    ) {
      bucket.singleDigest = file.contentDigest.trim();
    } else if (bucket.fileCount > 1) {
      bucket.singleDigest = null;
    }
  }

  const results: GroupedGgufArtifact[] = [];
  for (const bucket of buckets.values()) {
    const isSharded = bucket.declaredTotals.size > 0;
    let complete: boolean;
    let missingShards: number[];
    let observedShards: number[];
    let shardCount: number;

    if (!isSharded) {
      complete = bucket.hasSingleFile;
      missingShards = [];
      observedShards = bucket.hasSingleFile ? [1] : [];
      shardCount = 1;
    } else if (bucket.declaredTotals.size > 1) {
      // Conflicting shard totals (e.g. mixed -of-00003 and -of-00004) -> incomplete
      const maxTotal = Math.max(...bucket.declaredTotals);
      const validation = validateGgufShardSet(
        Array.from(bucket.observedShardIndices),
        maxTotal,
      );
      complete = false;
      missingShards = validation.missingShards;
      observedShards = validation.observedShards;
      shardCount = maxTotal;
    } else {
      const total = Array.from(bucket.declaredTotals)[0]!;
      const validation = validateGgufShardSet(
        Array.from(bucket.observedShardIndices),
        total,
      );
      complete = validation.complete;
      missingShards = validation.missingShards;
      observedShards = validation.observedShards;
      shardCount = total;
    }

    results.push({
      groupPrefix: bucket.groupPrefix,
      baseName: bucket.baseName,
      canonicalStem: bucket.canonicalStem,
      quantization: bucket.quantization,
      auxiliary: bucket.auxiliary,
      logicalBytes: bucket.logicalBytes,
      allocatedBytes: bucket.hasUnknownAllocated ? null : bucket.allocatedBytes,
      shardCount,
      observedShards,
      complete,
      missingShards,
      contentDigest: !isSharded ? bucket.singleDigest : null,
    });
  }

  results.sort(
    (a, b) =>
      a.groupPrefix.localeCompare(b.groupPrefix) ||
      Number(a.auxiliary) - Number(b.auxiliary) ||
      a.baseName.localeCompare(b.baseName),
  );
  return results;
}
