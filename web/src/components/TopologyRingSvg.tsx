import { useMemo } from 'react';
import type { ClusterTopology, EngineSnapshot, NodeSnapshot } from '@shared/types';
import { fmtRateBytes, fmtShortModelName, fmtTps, isNum } from '@/lib/format';
import { useNavigate } from '@/lib/router';

export interface TopologyRingSvgProps {
  nodes: NodeSnapshot[];
  topology: ClusterTopology;
  compact?: boolean;
}

interface NodePos {
  node: NodeSnapshot;
  x: number;
  y: number;
}

function shortNodeDisplayName(name: string, maxChars: number): string {
  const clean = name.replace(/\.local$/i, '');
  if (clean.length <= maxChars) return clean;
  return `${clean.slice(0, maxChars - 1)}…`;
}

function formatTopologySubLabel(raw: string, maxChars: number): string {
  let clean = fmtShortModelName(raw).trim();
  if (clean.length > maxChars) {
    clean = clean.replace(/\s*\([^)]*\)\s*$/, '').trim();
  }
  if (clean.length <= maxChars) return clean;
  const trimmed = clean
    .slice(0, maxChars - 1)
    .replace(/[\s(\-·/,]+$/, '');
  return `${trimmed}…`;
}

function pickPrimaryEngine(engines: EngineSnapshot[]): EngineSnapshot | undefined {
  const nonSidecar = engines.filter((e) => e.role !== 'sidecar');
  const llmBackends = new Set([
    'tensorfold',
    'ds41-fast',
    'hyperflare',
    'nemochonk',
    'strata',
    'tundra',
    'splash',
    'mtplx',
    'kaillm',
    'nativ',
    'lucebox',
    'mlx-serve',
    'omlx',
    'sushi',
    'anemll-forge',
    'localcode',
    'vllm',
    'sglang',
    'llama.cpp',
    'ollama',
    'openai-compat',
  ]);
  return (
    nonSidecar.find((e) =>
      Array.isArray(e.currentlyActiveModels)
        ? e.currentlyActiveModels.length > 0
        : (e.activeModels?.length ?? 0) > 0,
    ) ??
    nonSidecar.find((e) => isNum(e.decodeTps) && e.decodeTps > 0.1) ??
    nonSidecar.find((e) => llmBackends.has(e.backend)) ??
    nonSidecar[0]
  );
}

/**
 * Compute non-overlapping ellipse radii (rx, ry) for N >= 5 DGX nodes so
 * adjacent axis-aligned node cards never overlap or clip at any ring size (5–16+ nodes).
 */
function solveDgxRingRadii(
  count: number,
  nodeBoxW: number,
  nodeBoxH: number,
  compact: boolean,
): { rx: number; ry: number } {
  const padX = compact ? 14 : 24;
  const padY = compact ? 12 : 20;
  const reqW = nodeBoxW + padX;
  const reqH = nodeBoxH + padY;

  let rx = compact ? 156 : 220;
  let ry = compact ? 52 : 90;

  const angles = Array.from(
    { length: count },
    (_, i) => -Math.PI / 2 + (i / count) * Math.PI * 2,
  );

  // Pairwise expansion guarantees |dx| >= reqW OR |dy| >= reqH for all node pairs
  for (let iter = 0; iter < 12; iter++) {
    let adjusted = false;
    for (let i = 0; i < count; i++) {
      for (let j = i + 1; j < count; j++) {
        const udx = Math.abs(Math.cos(angles[i]) - Math.cos(angles[j]));
        const udy = Math.abs(Math.sin(angles[i]) - Math.sin(angles[j]));
        const dx = udx * rx;
        const dy = udy * ry;
        if (dx < reqW - 0.5 && dy < reqH - 0.5) {
          const rxNeeded = udx > 1e-4 ? reqW / udx : Infinity;
          const ryNeeded = udy > 1e-4 ? reqH / udy : Infinity;
          // Prefer whichever axis requires less relative expansion while keeping aspect balanced
          const xScale = rxNeeded / rx;
          const yScale = ryNeeded / ry;
          if (yScale <= xScale * 1.15) {
            ry = Math.ceil(ryNeeded);
          } else {
            rx = Math.ceil(rxNeeded);
          }
          adjusted = true;
        }
      }
    }
    if (!adjusted) break;
  }

  return { rx, ry };
}

export function TopologyRingSvg({
  nodes,
  topology,
  compact = false,
}: TopologyRingSvgProps) {
  const navigate = useNavigate();

  const dgxCount = nodes.filter((n) => n.platform === 'dgx-spark').length;
  const otherCount = nodes.length - dgxCount;

  const baseWidth = compact ? 468 : 760;
  const nodeBoxW = compact ? 112 : 154;
  const nodeBoxH = compact ? 38 : 52;
  const minGap = compact ? 10 : 18;
  const sidePad = compact ? 10 : 18;
  const vPad = compact ? 14 : 22;

  const largeDgxRadii =
    dgxCount > 4
      ? solveDgxRingRadii(dgxCount, nodeBoxW, nodeBoxH, compact)
      : null;

  const width = largeDgxRadii
    ? Math.max(baseWidth, Math.ceil(largeDgxRadii.rx * 2 + nodeBoxW + sidePad * 2))
    : baseWidth;

  const maxOthersPerRow = Math.max(
    1,
    Math.floor((width - sidePad * 2 + minGap) / (nodeBoxW + minGap)),
  );
  const otherRowCount =
    otherCount > 0 ? Math.ceil(otherCount / maxOthersPerRow) : 0;
  const rowPitch = nodeBoxH + (compact ? 22 : 34);
  const dgxSectionH =
    dgxCount > 4 && largeDgxRadii
      ? Math.ceil(largeDgxRadii.ry * 2 + nodeBoxH + vPad * 2)
      : dgxCount > 0
        ? compact
          ? 156
          : 254
        : compact
          ? 12
          : 18;
  const height =
    otherRowCount > 0
      ? dgxSectionH + otherRowCount * rowPitch + (compact ? 10 : 20)
      : dgxCount > 4
        ? dgxSectionH
        : compact
          ? 164
          : 300;

  const { positions, posById, ringCenterY } = useMemo(() => {
    const dgx = nodes.filter((n) => n.platform === 'dgx-spark');
    const others = nodes.filter((n) => n.platform !== 'dgx-spark');

    // Determine which "other" nodes are interconnected so we place linked peers cleanly with wide gap
    const linkedIds = new Set<string>();
    for (const l of topology.links) {
      if (others.some((o) => o.id === l.sourceNodeId) && others.some((o) => o.id === l.targetNodeId)) {
        linkedIds.add(l.sourceNodeId);
        linkedIds.add(l.targetNodeId);
      }
    }
    const linkedOthers = others.filter((o) => linkedIds.has(o.id));
    const standaloneOthers = others.filter((o) => !linkedIds.has(o.id));
    const orderedOthers = [...linkedOthers, ...standaloneOthers];

    const pts: NodePos[] = [];
    const rCenterX = width / 2;
    const rCenterY =
      dgx.length > 4
        ? dgxSectionH / 2
        : compact
          ? otherCount > 0
            ? 72
            : height / 2
          : otherCount > 0
            ? 122
            : height / 2;

    if (dgx.length === 4) {
      const xOff = compact ? 156 : 210;
      const yOff = compact ? 44 : 72;
      const coords = [
        { x: rCenterX - xOff, y: rCenterY - yOff },
        { x: rCenterX + xOff, y: rCenterY - yOff },
        { x: rCenterX + xOff, y: rCenterY + yOff },
        { x: rCenterX - xOff, y: rCenterY + yOff },
      ];
      dgx.forEach((n, i) => pts.push({ node: n, x: coords[i].x, y: coords[i].y }));
    } else if (dgx.length > 4 && largeDgxRadii) {
      dgx.forEach((n, i) => {
        const angle = -Math.PI / 2 + (i / dgx.length) * Math.PI * 2;
        pts.push({
          node: n,
          x: rCenterX + Math.cos(angle) * largeDgxRadii.rx,
          y: rCenterY + Math.sin(angle) * largeDgxRadii.ry,
        });
      });
    } else if (dgx.length > 0) {
      const rx = compact ? 148 : 210;
      const ry = compact ? 44 : 78;
      dgx.forEach((n, i) => {
        const angle = -Math.PI * 0.75 + (i / dgx.length) * Math.PI * 2;
        pts.push({
          node: n,
          x: rCenterX + Math.cos(angle) * rx,
          y: rCenterY + Math.sin(angle) * ry,
        });
      });
    }

    if (orderedOthers.length > 0) {
      const otherStartY = dgxSectionH + nodeBoxH / 2 + (compact ? 10 : 18);
      if (otherRowCount === 1) {
        const yRow = otherStartY;
        if (orderedOthers.length === 1) {
          pts.push({ node: orderedOthers[0], x: rCenterX, y: yRow });
        } else if (orderedOthers.length === 2) {
          const inset = compact ? Math.round(width * 0.205) : Math.round(width * 0.224);
          pts.push({ node: orderedOthers[0], x: inset, y: yRow });
          pts.push({ node: orderedOthers[1], x: width - inset, y: yRow });
        } else if (orderedOthers.length === 3 && width === baseWidth) {
          // Wide inner gap between linked peers for TB5/10GbE pills
          if (compact) {
            pts.push({ node: orderedOthers[0], x: 60, y: yRow });
            pts.push({ node: orderedOthers[1], x: 262, y: yRow });
            pts.push({ node: orderedOthers[2], x: 408, y: yRow });
          } else {
            pts.push({ node: orderedOthers[0], x: 96, y: yRow });
            pts.push({ node: orderedOthers[1], x: 404, y: yRow });
            pts.push({ node: orderedOthers[2], x: 664, y: yRow });
          }
        } else {
          const margin = nodeBoxW / 2 + sidePad;
          orderedOthers.forEach((n, i) => {
            const x =
              margin + (i / (orderedOthers.length - 1)) * (width - margin * 2);
            pts.push({ node: n, x, y: yRow });
          });
        }
      } else {
        // Adaptive multi-row layout for larger non-DGX fleets (>3 compact / >4 full)
        const basePerRow = Math.ceil(orderedOthers.length / otherRowCount);
        const margin = nodeBoxW / 2 + sidePad;
        let idx = 0;
        for (let r = 0; r < otherRowCount; r++) {
          const remaining = orderedOthers.length - idx;
          const rowsLeft = otherRowCount - r;
          const colsInRow = Math.min(
            maxOthersPerRow,
            Math.max(1, Math.min(basePerRow, Math.ceil(remaining / rowsLeft))),
          );
          const yRow = otherStartY + r * rowPitch;
          for (let c = 0; c < colsInRow && idx < orderedOthers.length; c++) {
            const n = orderedOthers[idx++];
            let x: number;
            if (colsInRow === 1) {
              x = rCenterX;
            } else if (colsInRow === 2) {
              const inset = compact ? Math.round(width * 0.248) : Math.round(width * 0.263);
              x = c === 0 ? inset : width - inset;
            } else {
              x = margin + (c / (colsInRow - 1)) * (width - margin * 2);
            }
            pts.push({ node: n, x, y: yRow });
          }
        }
      }
    }

    const map = new Map<string, NodePos>();
    for (const p of pts) map.set(p.node.id, p);
    return { positions: pts, posById: map, ringCenterY: rCenterY };
  }, [
    nodes,
    topology.links,
    width,
    baseWidth,
    height,
    compact,
    otherCount,
    nodeBoxW,
    nodeBoxH,
    sidePad,
    dgxSectionH,
    otherRowCount,
    maxOthersPerRow,
    rowPitch,
    largeDgxRadii,
  ]);

  const roceLinks = topology.links.filter((l) => l.kind !== 'tp');
  const tpLinks = topology.links.filter((l) => l.kind === 'tp');

  return (
    <div className="relative w-full select-none">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className={`mx-auto block h-auto w-full overflow-visible ${
          compact && otherRowCount <= 1 && dgxCount <= 4 ? 'max-h-[272px]' : ''
        }`}
        role="img"
        aria-label="Cluster Interconnect and Distributed Topology"
      >
        {/* RoCEv2 / Thunderbolt / 10GbE Interconnect Links */}
        {roceLinks.map((link) => {
          const a = posById.get(link.sourceNodeId);
          const b = posById.get(link.targetNodeId);
          if (!a || !b) return null;

          // Detect parallel links between the same node pair (e.g. TB5 RDMA + 10GbE Direct)
          const pairKey = [link.sourceNodeId, link.targetNodeId].sort().join('|');
          const siblings = roceLinks.filter(
            (l) => [l.sourceNodeId, l.targetNodeId].sort().join('|') === pairKey,
          );
          const sibIdx = siblings.findIndex((l) => l.id === link.id);
          const sibOffset =
            siblings.length > 1 ? (sibIdx - (siblings.length - 1) / 2) * (compact ? 19 : 24) : 0;

          const totalBps = (link.rxBytesPerSec ?? 0) + (link.txBytesPerSec ?? 0);
          const active = totalBps > 50_000;
          const isTb = link.kind === 'thunderbolt';
          const isInferred = link.inferred === true;
          const activeStroke = isTb ? 'var(--status-violet)' : 'var(--status-info)';
          const stroke =
            link.state === 'down'
              ? 'var(--status-danger)'
              : link.state === 'degraded'
                ? 'var(--status-warning)'
                : active
                  ? activeStroke
                  : isTb
                    ? 'var(--status-violet)'
                    : 'var(--border-strong)';

          // Perpendicular unit vector for dual-rail / parallel sibling offset
          const dx = b.x - a.x;
          const dy = b.y - a.y;
          const len = Math.hypot(dx, dy) || 1;
          const ux = -dy / len;
          const uy = dx / len;
          const ox = ux * sibOffset;
          const oy = uy * sibOffset;
          const nx = ux * 2.5;
          const ny = uy * 2.5;
          const midX = (a.x + b.x) / 2 + ox;
          const midY = (a.y + b.y) / 2 + oy;

          const basePillText = active
            ? fmtRateBytes(totalBps)
            : isTb
              ? `${link.rateGbps ?? 80}G TB5`
              : link.kind === 'lan'
                ? `${link.rateGbps ?? 10}GbE`
                : `${link.rails}×${link.rateGbps ?? 200}G`;
          const pillText = isInferred
            ? compact
              ? `~${basePillText}`
              : `${basePillText} (inferred)`
            : basePillText;

          const pillW = Math.max(
            compact ? 58 : 78,
            Math.round(pillText.length * (compact ? 5.6 : 6.4) + (compact ? 12 : 16)),
          );
          const pillH = compact ? 15 : 18;
          const lineDash = isInferred ? '4 4' : undefined;

          return (
            <g key={link.id}>
              {isInferred && (
                <title>
                  Inferred Thunderbolt link (unconfirmed peer subnet — excluded from strict RDMA placement)
                </title>
              )}
              {link.rails >= 2 ? (
                <>
                  <line
                    x1={a.x + ox + nx}
                    y1={a.y + oy + ny}
                    x2={b.x + ox + nx}
                    y2={b.y + oy + ny}
                    stroke={stroke}
                    strokeWidth={active ? 1.8 : 1.3}
                    strokeOpacity={isInferred ? 0.5 : active ? 0.85 : 0.55}
                    strokeDasharray={lineDash}
                  />
                  <line
                    x1={a.x + ox - nx}
                    y1={a.y + oy - ny}
                    x2={b.x + ox - nx}
                    y2={b.y + oy - ny}
                    stroke={stroke}
                    strokeWidth={active ? 1.8 : 1.3}
                    strokeOpacity={isInferred ? 0.5 : active ? 0.85 : 0.55}
                    strokeDasharray={lineDash}
                  />
                </>
              ) : (
                <line
                  x1={a.x + ox}
                  y1={a.y + oy}
                  x2={b.x + ox}
                  y2={b.y + oy}
                  stroke={stroke}
                  strokeWidth={isInferred ? 1.4 : 1.6}
                  strokeOpacity={isInferred ? 0.55 : 0.75}
                  strokeDasharray={lineDash}
                />
              )}

              {active && !isInferred && (
                <line
                  x1={a.x + ox}
                  y1={a.y + oy}
                  x2={b.x + ox}
                  y2={b.y + oy}
                  stroke={activeStroke}
                  strokeWidth={2}
                  strokeDasharray="4 8"
                  className="animate-roce-flow"
                />
              )}

              {/* Link rate / live throughput pill */}
              <g transform={`translate(${midX}, ${midY})`}>
                <rect
                  x={-pillW / 2}
                  y={-pillH / 2}
                  width={pillW}
                  height={pillH}
                  rx={4}
                  fill="var(--bg-surface)"
                  stroke={isInferred ? 'var(--border-strong)' : 'var(--border-subtle)'}
                  strokeWidth={1}
                  strokeDasharray={isInferred ? '2 2' : undefined}
                />
                <text
                  textAnchor="middle"
                  y={compact ? 2.5 : 3}
                  fontSize={compact ? 8 : 9.5}
                  className="mono-num"
                  fill={
                    isInferred
                      ? 'var(--text-muted)'
                      : active
                        ? activeStroke
                        : isTb
                          ? 'var(--status-violet)'
                          : 'var(--text-muted)'
                  }
                >
                  {pillText}
                </text>
              </g>
            </g>
          );
        })}

        {/* Active TP Distributed Pairing Highlights */}
        {tpLinks.map((link) => {
          const a = posById.get(link.sourceNodeId);
          const b = posById.get(link.targetNodeId);
          if (!a || !b) return null;
          const dx = Math.abs(b.x - a.x);
          const dy = Math.abs(b.y - a.y);
          const isVertical = dx < 20 && dy >= 20;
          const isHorizontal = dy < 20 && dx >= 20;
          const midX =
            compact && isVertical
              ? (a.x + b.x) / 2 + (a.x < width / 2 ? 56 : -56)
              : (a.x + b.x) / 2;
          const midY = compact
            ? isHorizontal
              ? (a.y + b.y) / 2 - 17
              : isVertical
                ? (a.y + b.y) / 2
                : (a.y + b.y) / 2 - 21
            : (a.y + b.y) / 2 - 22;
          const pillW = Math.max(
            compact ? 40 : 54,
            Math.round(link.label.length * (compact ? 6 : 7.5) + (compact ? 14 : 18)),
          );
          const pillH = compact ? 15 : 18;

          return (
            <g key={link.id}>
              <line
                x1={a.x}
                y1={a.y}
                x2={b.x}
                y2={b.y}
                stroke="var(--accent)"
                strokeWidth={2}
                strokeDasharray="5 4"
                className="animate-roce-flow"
              />
              <g transform={`translate(${midX}, ${midY})`}>
                <rect
                  x={-pillW / 2}
                  y={-pillH / 2}
                  width={pillW}
                  height={pillH}
                  rx={pillH / 2}
                  fill="var(--accent-soft)"
                  stroke="var(--accent-border)"
                  strokeWidth={1}
                />
                <text
                  textAnchor="middle"
                  y={compact ? 2.5 : 3}
                  fontSize={compact ? 8 : 9.5}
                  fontWeight={600}
                  className="mono-num"
                  fill="var(--accent)"
                >
                  {link.label}
                </text>
              </g>
            </g>
          );
        })}

        {/* DGX Ring Center Label */}
        {dgxCount >= 4 && (
          <g transform={`translate(${width / 2}, ${compact ? ringCenterY + 13 : ringCenterY})`}>
            <rect
              x={compact ? -44 : -56}
              y={compact ? -11 : -13}
              width={compact ? 88 : 112}
              height={compact ? 22 : 26}
              rx={4}
              fill="var(--bg-surface)"
              fillOpacity={0.92}
            />
            <text
              textAnchor="middle"
              y={-2}
              fontSize={compact ? 8 : 10}
              fontWeight={600}
              letterSpacing="0.06em"
              fill="var(--text-muted)"
            >
              DUAL-RAIL 200G
            </text>
            <text
              textAnchor="middle"
              y={compact ? 8 : 10}
              fontSize={compact ? 7.5 : 9.5}
              className="mono-num"
              fill="var(--text-muted)"
              opacity={0.8}
            >
              RoCEv2 MESH
            </text>
          </g>
        )}

        {/* Clickable Node Cards inside SVG */}
        {positions.map(({ node, x, y }) => {
          const totalDecode = node.engines.reduce((sum, e) => sum + (e.decodeTps ?? 0), 0);
          const primaryEngine = pickPrimaryEngine(node.engines);
          const statusColor =
            node.status === 'online'
              ? 'var(--status-success)'
              : node.status === 'degraded'
                ? 'var(--status-warning)'
                : 'var(--status-danger)';
          const borderColor =
            node.role === 'head'
              ? 'var(--accent-border)'
              : node.role === 'follower'
                ? 'rgba(56, 189, 248, 0.35)'
                : node.platform === 'lucebox'
                  ? 'var(--accent-border)'
                  : node.platform === 'http-endpoint'
                    ? 'color-mix(in srgb, var(--status-cyan) 40%, transparent)'
                    : node.platform === 'apple-silicon'
                      ? 'rgba(167, 139, 250, 0.3)'
                      : 'var(--border-default)';

          const displayName = shortNodeDisplayName(node.name, compact ? 11 : 14);
          const engActive = primaryEngine
            ? Array.isArray(primaryEngine.currentlyActiveModels)
              ? primaryEngine.currentlyActiveModels
              : (primaryEngine.activeModels ?? [])
            : [];
          const engUnloaded = Boolean(
            primaryEngine &&
              Array.isArray(primaryEngine.residentModels) &&
              primaryEngine.residentModels.length === 0 &&
              engActive.length === 0,
          );
          const primaryModelName =
            engActive[0] ?? (engUnloaded ? null : (primaryEngine?.model ?? null));
          const subText =
            node.role === 'follower'
              ? `TP=${node.tpSize ?? 2} → ${node.peerNodeId ?? 'head'}`
              : totalDecode > 0.1
                ? `${fmtTps(totalDecode)} tok/s`
                : primaryModelName
                  ? formatTopologySubLabel(primaryModelName, compact ? 15 : 21)
                  : node.platform === 'lucebox' || node.platform === 'http-endpoint'
                    ? node.status === 'degraded'
                      ? primaryEngine?.extra?.authRequired === true
                        ? 'Auth required'
                        : 'Degraded'
                      : 'HTTP API'
                    : node.staticInfo.ringIp ?? 'Idle';

          const subColor =
            totalDecode > 0.1 || node.role === 'head'
              ? 'var(--accent)'
              : node.role === 'follower'
                ? 'var(--status-info)'
                : 'var(--text-secondary)';

          return (
            <g
              key={node.id}
              transform={`translate(${x - nodeBoxW / 2}, ${y - nodeBoxH / 2})`}
              onClick={() => navigate(`/node/${encodeURIComponent(node.id)}`)}
              className="cursor-pointer transition-opacity hover:opacity-90"
            >
              <title>{`${node.name} (${node.staticInfo.chipLabel})${primaryModelName ? ` · ${fmtShortModelName(primaryModelName)}` : ''}`}</title>
              <rect
                width={nodeBoxW}
                height={nodeBoxH}
                rx={7}
                fill="var(--bg-elevated)"
                stroke={borderColor}
                strokeWidth={node.role === 'head' ? 1.5 : 1}
              />
              <circle cx={10} cy={compact ? 13 : 15} r={compact ? 2.5 : 3} fill={statusColor} />
              <text
                x={compact ? 17 : 19}
                y={compact ? 16 : 18.5}
                fontSize={compact ? 9.5 : 11.5}
                fontWeight={600}
                fill="var(--text-primary)"
              >
                {displayName}
              </text>
              {node.gpu?.utilPct !== null && node.gpu?.utilPct !== undefined && (
                <text
                  x={nodeBoxW - 6}
                  y={compact ? 16 : 18.5}
                  textAnchor="end"
                  fontSize={compact ? 8 : 9.5}
                  className="mono-num"
                  fill="var(--text-muted)"
                >
                  {Math.round(node.gpu.utilPct)}%
                </text>
              )}
              <text
                x={compact ? 9 : 10}
                y={nodeBoxH - (compact ? 8 : 11)}
                fontSize={compact ? 8 : 10}
                className="mono-num"
                fill={subColor}
              >
                {subText}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}
