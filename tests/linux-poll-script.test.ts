import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { DgxCollector } from '../server/collectors/dgxCollector.ts';
import { EngineProbe } from '../server/collectors/engineProbe.ts';

const SHELLS = ['/bin/sh', '/bin/dash', '/bin/bash', '/bin/zsh'].filter((s) => fs.existsSync(s));

/** The exact scripts a poll sends to a node, captured without any transport. */
async function captureScripts(): Promise<{
  core: string;
  slow: string;
  storageLocal: string;
}> {
  const scripts = { core: '', slow: '', storageLocal: '' };
  const collector = new DgxCollector(
    {
      id: 'gpu-1',
      name: 'GPU',
      platform: 'linux-gpu',
      host: '192.0.2.10',
      connection: 'ssh',
      enabled: true,
      order: 0,
    },
    new EngineProbe(),
    async (script, _timeoutMs, kind) => {
      if (kind === 'core') scripts.core = script;
      else if (kind === 'slow') scripts.slow = script;
      else if (kind === 'storage-local') scripts.storageLocal = script;
      throw new Error('captured');
    },
  );
  await collector.poll();
  collector.dispose();
  return scripts;
}

/** A fake machine: sysfs/procfs files, canned Linux tools, and a log of every command started. */
function fakeMachine(t: test.TestContext, files: Record<string, string>, tools: Record<string, string>) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'polydash-poll-script-'));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  const log = path.join(root, 'started.log');
  const write = (rel: string, body: string, mode = 0o644) => {
    const file = path.join(root, rel);
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file, body, { mode });
  };
  for (const [rel, body] of Object.entries(files)) {
    // "dir/" entries: as a value file, a directory opens but fails on read, like a sensor returning EIO.
    if (rel.endsWith('/')) fs.mkdirSync(path.join(root, rel), { recursive: true });
    else write(rel, body);
  }
  for (const name of ['cat', 'tr', 'cut', 'grep', 'sort', 'head', 'tail', 'basename', 'ls']) {
    write(`bin/${name}`, `#!/bin/sh\necho ${name} >> "${log}"\nPATH=/usr/bin:/bin\nexec ${name} "$@"\n`, 0o755);
  }
  for (const [name, body] of Object.entries(tools)) {
    write(`bin/${name}`, `#!/bin/sh\necho ${name} >> "${log}"\n${body}\n`, 0o755);
  }
  return {
    write,
    run(shell: string, script: string) {
      fs.writeFileSync(log, '');
      const rooted = script.replace(/(?<![\w.])\/(?:sys|proc|etc|opt\/rocm)\//g, (m) => root + m);
      const args = shell.endsWith('zsh') ? ['--emulate', 'sh', '-c', rooted] : ['-c', rooted];
      const out = execFileSync(shell, args, {
        encoding: 'utf8',
        env: { PATH: `${root}/bin:/usr/bin:/bin`, LC_ALL: 'C' },
      });
      return { out, started: fs.readFileSync(log, 'utf8').trim().split('\n').length };
    },
  };
}

const section = (out: string, from: string, to?: string): string =>
  out.slice(out.indexOf(`===${from}===\n`) + from.length + 7, to ? out.indexOf(`===${to}===\n`) : undefined);

const HWMON = 'sys/class/hwmon';
const HCA = 'sys/class/infiniband';
const CARD = 'sys/class/drm/card1/device';

const FILES: Record<string, string> = {
  'proc/88/cmdline': 'python\0-m\0serve\nr\r\0',
  'proc/9/cmdline': `${'x'.repeat(1030)}\0`,
  'proc/1207/cmdline': '',
  'proc/meminfo': 'MemTotal: 1 kB\nMemFree: 1 kB',
  'proc/stat': 'cpu  1 2 3 4\ncpu0 1 2 3 4\n',
  'proc/loadavg': '0.1 0.2 0.3 1/9 99\n',
  'proc/uptime': '12.5 30.1\n',
  'proc/diskstats': '8 0 sda 1\n',
  'proc/self/mountinfo':
    '26 1 259:2 / / rw,relatime shared:1 - ext4 /dev/nvme0n1p2 rw\n',
  'proc/net/dev': 'eth0: 1 2\n',
  [`${HWMON}/hwmon0/name`]: 'nvme\n',
  [`${HWMON}/hwmon0/temp1_input`]: '45850\n',
  [`${HWMON}/hwmon0/temp1_label`]: 'Composite\n',
  [`${HWMON}/hwmon0/temp2_input`]: '51000',
  [`${HWMON}/hwmon0/temp3_input/`]: '',
  [`${HWMON}/hwmon0/temp3_label`]: 'a|b  c \r\n\n',
  [`${HWMON}/hwmon0/fan1_input`]: '1200\n900\n\n',
  [`${HWMON}/hwmon1/temp1_input`]: '',
  [`${HWMON}/hwmon2/name/`]: '',
  [`${HWMON}/hwmon3/name`]: '',
  [`${HCA}/mlx5_0/ports/1/state`]: '4: ACTIVE\n',
  [`${HCA}/mlx5_0/ports/1/phys_state`]: '5: LinkUp\n',
  [`${HCA}/mlx5_0/ports/1/rate`]: '200 Gb/sec (4X HDR)\n',
  [`${HCA}/mlx5_0/ports/1/link_layer`]: 'Ethernet\n',
  [`${HCA}/mlx5_0/ports/1/counters/port_rcv_data`]: '123\n',
  [`${HCA}/mlx5_0/ports/1/counters/port_xmit_data/`]: '',
  [`${HCA}/mlx5_0/ports/1/hw_counters/roce_adp_retrans`]: '7\n',
  [`${HCA}/mlx5_0/device/net/enp1s0f0np0/`]: '',
  [`${HCA}/mlx5_1/ports/1/`]: '',
  [`${HCA}/mlx5_2/ports/1/state`]: '1: DOWN\n',
  [`${HCA}/mlx5_2/device/net/eth9/`]: '',
  [`${HCA}/mlx5_2/device/net/eth10/`]: '',
  'sys/class/net/enp1s0f0np0/mtu': '9000\n',
  'sys/class/net/enp1s0f0np0/operstate': 'up\n',
  'sys/class/net/enp1s0f0np0/speed': '200000\n',
  'sys/class/net/eth10/mtu': '1500\n',
  'sys/class/net/eth10/speed/': '',
  [`${CARD}/vendor`]: '0x1002\n',
  [`${CARD}/device`]: '0x7551\n',
  [`${CARD}/product_name`]: 'Radeon|PRO\r\n',
  [`${CARD}/gpu_busy_percent`]: ' 7 \t\r\n',
  [`${CARD}/mem_info_vram_used/`]: '',
  [`${CARD}/mem_info_vram_total`]: '34208743424\n',
  [`${CARD}/pp_dpm_sclk`]: '0: 500Mhz\n1: 900Mhz *\n2: 2900Mhz *',
  [`${CARD}/hwmon/hwmon4/temp1_input`]: '41000\n',
  [`${CARD}/hwmon/hwmon4/power1_input`]: '35000000\n',
  'sys/class/drm/card0/device/vendor': '0x10de\n',
  'sys/class/drm/card1-DP-1/device/vendor': '0x1002\n',
};

const TOOLS: Record<string, string> = {
  'nvidia-smi': `case "$1" in *compute-apps*) printf '88, python, 10, GPU-0\\n 9 ,x, 1, GPU-0\\n1207, y, 1, GPU-0\\n88, python, 5, GPU-1\\n4040, gone, 1, GPU-0\\n[N/A], z, 1, GPU-0\\n' ;; esac`,
  ps: `printf '      9    1207\\n     88      61\\n'`,
  df: `printf 'Filesystem Type 1024-blocks Used Available Capacity Mounted on\\n/dev/nvme0n1p2 ext4 1000000 400000 600000 40%% /\\n'`,
  ss: `printf 'LISTEN 0 1 *:80 *:* users:(("x",pid=88,fd=3),("x",pid=9,fd=3))\\nLISTEN 0 1 *:81 *:* users:(("x",pid=4040,fd=3))\\n'`,
  ip: 'true',
  docker: 'exit 1',
};

/** Recorded from the cat/tr/basename version of the scripts, run with dash on the same files. */
const EXPECTED = {
  procArgs: [
    'PROC|1207||',
    'PROC|88|61|python -m serve r  ',
    `PROC|9|1207|${'x'.repeat(1024)}`,
    '',
  ].join('\n'),
  amd: [
    'AMDGPU|card1|0x7551|Radeon PRO  |7||34208743424|||1: 900Mhz * |41000||35000000||2: 2900Mhz *||',
    '',
  ].join('\n'),
  proc: [
    'MemTotal: 1 kB',
    'MemFree: 1 kB===STAT===',
    'cpu  1 2 3 4',
    '===LOAD===',
    '0.1 0.2 0.3 1/9 99',
    '===UPTIME===',
    '12.5 30.1',
    '===DISKSTATS===',
    '8 0 sda 1',
    '===NETDEV===',
    'eth0: 1 2',
    '',
  ].join('\n'),
  hwmon: [
    'HWMON|hwmon0|nvme',
    'SENSOR|temp1_input|Composite|45850',
    'SENSOR|temp2_input||51000',
    'SENSOR|temp3_input|a|b  c \r|',
    'SENSOR|fan1_input||1200',
    '900',
    'HWMON|hwmon1|unknown',
    'SENSOR|temp1_input||',
    'HWMON|hwmon2|unknown',
    'HWMON|hwmon3|',
    '',
  ].join('\n'),
  rdma: [
    'RDMA|mlx5_0|enp1s0f0np0|4: ACTIVE|5: LinkUp|200 Gb/sec (4X HDR)|Ethernet|9000|123||||||||7',
    'RDMA|mlx5_1|||||||||||||||',
    'RDMA|mlx5_2|eth10|1: DOWN||||1500|||||||||',
    '',
  ].join('\n'),
  links: [
    'LINK|enp1s0f0np0|up|200000|9000',
    'LINK|eth10|unknown||1500',
    '',
  ].join('\n'),
  portArgs: [
    'PPROC|88|python -m serve r  ',
    `PPROC|9|${'x'.repeat(1024)}`,
    '',
  ].join('\n'),
};

test('Linux poll scripts print exact values for missing, empty, failing, multi-line and odd files in every sh', async (t) => {
  const { core, slow, storageLocal } = await captureScripts();
  const machine = fakeMachine(t, FILES, TOOLS);

  assert.equal(
    core.includes('===DF==='),
    false,
    'FAST_POLL_SCRIPT must NOT invoke df (prevents hung NAS from stalling core telemetry)',
  );
  assert.equal(
    slow.includes('===DF==='),
    false,
    'SLOW_POLL_SCRIPT must NOT invoke df (protects Docker/ports/interfaces from hung NAS)',
  );
  assert.ok(
    storageLocal.includes('df -l '),
    'Isolated Linux local storage script must use df -l (local filesystems only)',
  );

  for (const shell of SHELLS) {
    const { out } = machine.run(shell, core);
    assert.equal(section(out, 'GPU_PROC_ARGS', 'AMD_GPU'), EXPECTED.procArgs, shell);
    assert.equal(section(out, 'AMD_GPU', 'MEMINFO'), EXPECTED.amd, shell);
    assert.equal(section(out, 'MEMINFO', 'HWMON'), EXPECTED.proc, shell);
    assert.equal(section(out, 'HWMON', 'RDMA'), EXPECTED.hwmon, shell);
    assert.equal(section(out, 'RDMA'), EXPECTED.rdma, shell);

    const slowOut = machine.run(shell, slow).out;
    assert.equal(section(slowOut, 'LINKS', 'DOCKER_STATUS'), EXPECTED.links, shell);
    assert.equal(section(slowOut, 'PORT_PROC_ARGS'), EXPECTED.portArgs, shell);

    const storageOut = machine.run(shell, storageLocal).out;
    assert.equal(
      section(storageOut, 'MOUNTINFO', 'DF_LOCAL'),
      '26 1 259:2 / / rw,relatime shared:1 - ext4 /dev/nvme0n1p2 rw\n',
      shell,
    );
    assert.equal(
      section(storageOut, 'DF_LOCAL', 'DF_LOCAL_RC'),
      'Filesystem Type 1024-blocks Used Available Capacity Mounted on\n/dev/nvme0n1p2 ext4 1000000 400000 600000 40% /\n',
      shell,
    );
    assert.equal(section(storageOut, 'DF_LOCAL_RC').trim(), '0', shell);
  }
});

test('Linux poll script starts no extra process per temperature sensor or RDMA port', async (t) => {
  const { core } = await captureScripts();
  const machine = fakeMachine(t, FILES, TOOLS);
  const before = machine.run('/bin/sh', core);
  for (let i = 10; i < 50; i += 1) {
    machine.write(`${HWMON}/hwmon0/temp${i}_input`, '40000\n');
    machine.write(`${HWMON}/hwmon0/temp${i}_label`, 'Extra\n');
  }
  for (let i = 3; i < 7; i += 1) {
    machine.write(`${HCA}/mlx5_${i}/ports/1/state`, '4: ACTIVE\n');
    machine.write(`${HCA}/mlx5_${i}/device/net/ib${i}/mtu`, '1\n');
  }
  const after = machine.run('/bin/sh', core);
  assert.equal(after.out.split('\n').length, before.out.split('\n').length + 44);
  assert.equal(after.started, before.started);
});
