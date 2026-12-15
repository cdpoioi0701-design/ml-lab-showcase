/*
 * R2D3-Style Interactive SVG Decision Tree Renderer
 * Supports both continuous numerical splits (Tab 2 Boundary Studio)
 * and binary Bag-of-Words splits (Tab 5 Chinese Review Classifier).
 */
(function (root) {
  'use strict';

  const SVG_NS = 'http://www.w3.org/2000/svg';

  function el(tag, attrs, text) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      Object.keys(attrs).forEach((k) => node.setAttribute(k, String(attrs[k])));
    }
    if (text != null) node.textContent = String(text);
    return node;
  }

  function computeTreeLayout(rootNode, maxDepthLimit) {
    const nodes = [];
    const edges = [];
    let leafCounter = 0;

    function walk(node, depth) {
      if (!node) return null;
      const forceLeaf = maxDepthLimit != null && depth >= maxDepthLimit;
      const isLeaf = node.isLeaf || forceLeaf || (!node.left && !node.right);
      const item = {
        raw: node,
        id: node.id,
        depth,
        isLeaf,
        xUnit: 0,
        children: []
      };

      if (isLeaf) {
        item.xUnit = leafCounter++;
      } else {
        const leftItem = walk(node.left, depth + 1);
        const rightItem = walk(node.right, depth + 1);
        if (leftItem) {
          item.children.push({ child: leftItem, branch: 'left' });
          edges.push({ from: item, to: leftItem, branch: 'left' });
        }
        if (rightItem) {
          item.children.push({ child: rightItem, branch: 'right' });
          edges.push({ from: item, to: rightItem, branch: 'right' });
        }
        if (leftItem && rightItem) {
          item.xUnit = 0.5 * (leftItem.xUnit + rightItem.xUnit);
        } else if (leftItem) {
          item.xUnit = leftItem.xUnit;
        } else if (rightItem) {
          item.xUnit = rightItem.xUnit;
        }
      }
      nodes.push(item);
      return item;
    }

    walk(rootNode, 0);
    const maxDepth = nodes.reduce((m, n) => Math.max(m, n.depth), 0);
    return { nodes, edges, leafCount: Math.max(1, leafCounter), maxDepth };
  }

  function renderDecisionTreeSVG(container, treeRoot, opts) {
    if (!container || !treeRoot) return;
    const o = opts || {};
    const activePathSet = new Set(o.activePathIds || []);
    const selectedNodeId = o.selectedNodeId;
    const mode = o.mode || 'numeric'; // 'numeric' | 'text'
    const classLabels = o.classLabels || ['常态日', '高峰日'];
    const shortNames = o.shortFeatureNames || {};
    const onNodeClick = o.onNodeClick || null;

    const layout = computeTreeLayout(treeRoot, o.maxRenderDepth || 5);
    const nodeW = mode === 'text' ? 98 : 92;
    const nodeH = 50;
    const colStep = nodeW + 10;
    const rowStep = 90;
    const padX = 14;
    const padY = 14;

    const totalW = Math.max(360, padX * 2 + (layout.leafCount - 1) * colStep + nodeW);
    const totalH = Math.max(205, padY * 2 + layout.maxDepth * rowStep + nodeH + 10);

    const svg = el('svg', {
      viewBox: `0 0 ${totalW} ${totalH}`,
      class: 'tree-svg',
      role: 'img',
      'aria-label': '交互式决策树路径图'
    });

    const nodePos = new Map();
    layout.nodes.forEach((n) => {
      const cx = padX + nodeW / 2 + n.xUnit * colStep;
      const cy = padY + nodeH / 2 + n.depth * rowStep;
      nodePos.set(n.id, { cx, cy });
    });

    // Edges
    layout.edges.forEach((edge) => {
      const p1 = nodePos.get(edge.from.id);
      const p2 = nodePos.get(edge.to.id);
      const isActive = activePathSet.has(edge.from.id) && activePathSet.has(edge.to.id);
      const x1 = p1.cx, y1 = p1.cy + nodeH / 2;
      const x2 = p2.cx, y2 = p2.cy - nodeH / 2;
      const midY = (y1 + y2) * 0.5;

      const d = `M ${x1} ${y1} C ${x1} ${midY}, ${x2} ${midY}, ${x2} ${y2}`;
      svg.appendChild(el('path', {
        d,
        fill: 'none',
        stroke: isActive ? '#D97706' : '#CBD5E1',
        'stroke-width': isActive ? 2.8 : 1.5,
        'stroke-linecap': 'round'
      }));

      // Branch tag placed cleanly at exact midpoint of vertical gap (never touches node frames)
      const tagText = mode === 'text'
        ? (edge.branch === 'left' ? '不含' : '含')
        : (edge.branch === 'left' ? '≤' : '>');
      const tx = (x1 + x2) * 0.5;
      const ty = midY;
      const tagW = mode === 'text' ? 30 : 22;
      svg.appendChild(el('rect', {
        x: tx - tagW / 2,
        y: ty - 9,
        width: tagW,
        height: 18,
        rx: 5,
        fill: isActive ? '#FEF3C7' : '#FFFFFF',
        stroke: isActive ? '#F59E0B' : '#CBD5E1',
        'stroke-width': 1.1
      }));
      svg.appendChild(el('text', {
        x: tx,
        y: ty + 3.8,
        'text-anchor': 'middle',
        fill: isActive ? '#92400E' : '#475569',
        'font-size': 10.5,
        'font-weight': 700,
        'font-family': '"JetBrains Mono", "Noto Sans SC", sans-serif'
      }, tagText));
    });

    // Nodes
    layout.nodes.forEach((n) => {
      const pos = nodePos.get(n.id);
      const raw = n.raw;
      const isActive = activePathSet.has(n.id);
      const isSelected = selectedNodeId === n.id;
      const x0 = pos.cx - nodeW / 2;
      const y0 = pos.cy - nodeH / 2;

      const g = el('g', {
        class: `tree-node ${isActive ? 'is-active' : ''} ${isSelected ? 'is-selected' : ''}`,
        style: onNodeClick ? 'cursor:pointer' : 'cursor:default'
      });

      const strokeColor = isSelected
        ? '#0F172A'
        : isActive
          ? '#D97706'
          : (n.isLeaf ? (raw.pred === 1 ? '#0D9488' : '#2563EB') : '#CBD5E1');
      const bgFill = isActive
        ? (n.isLeaf ? (raw.pred === 1 ? '#F0FDFA' : '#EFF6FF') : '#FFFBEB')
        : '#FFFFFF';

      g.appendChild(el('rect', {
        x: x0,
        y: y0,
        width: nodeW,
        height: nodeH,
        rx: 8,
        fill: bgFill,
        stroke: strokeColor,
        'stroke-width': isActive || isSelected ? 2.4 : 1.3
      }));

      // Top title text (crisp compact wording for leaf nodes)
      let titleText = '';
      if (n.isLeaf) {
        titleText = raw.pred === 1 ? classLabels[1] : classLabels[0];
      } else if (mode === 'text') {
        titleText = `含「${raw.featureName}」?`;
      } else {
        const fname = shortNames[raw.featureName] || raw.featureName || ('f' + raw.featureIndex);
        titleText = `${fname} ≤ ${Number(raw.threshold).toFixed(1)}`;
      }

      g.appendChild(el('text', {
        x: pos.cx,
        y: y0 + 18,
        'text-anchor': 'middle',
        fill: n.isLeaf ? (raw.pred === 1 ? '#0F766E' : '#1D4ED8') : '#0F172A',
        'font-size': 13,
        'font-weight': 800,
        'font-family': '"Noto Sans SC", "JetBrains Mono", sans-serif'
      }, titleText));

      // Sub text: crisp compact probability + sample count
      const p1Pct = Math.round((raw.p1 || 0) * 100);
      const subText = n.isLeaf ? `${p1Pct}% · n=${raw.n}` : `n=${raw.n} · ${p1Pct}%`;
      g.appendChild(el('text', {
        x: pos.cx,
        y: y0 + 34,
        'text-anchor': 'middle',
        fill: '#475569',
        'font-size': 10.5,
        'font-weight': 600,
        'font-family': '"JetBrains Mono", monospace'
      }, subText));

      // Purity mini bar at bottom of node (R2D3 signature)
      const barPad = 8;
      const barW = nodeW - barPad * 2;
      const posW = Math.round(barW * (raw.p1 || 0));
      g.appendChild(el('rect', {
        x: x0 + barPad,
        y: y0 + nodeH - 8,
        width: barW,
        height: 4,
        rx: 2,
        fill: '#2563EB'
      }));
      if (posW > 0) {
        g.appendChild(el('rect', {
          x: x0 + barPad,
          y: y0 + nodeH - 8,
          width: posW,
          height: 4,
          rx: 2,
          fill: '#0D9488'
        }));
      }

      if (onNodeClick) {
        g.addEventListener('click', () => onNodeClick(n.id, raw));
      }
      svg.appendChild(g);
    });

    container.innerHTML = '';
    container.appendChild(svg);
  }

  root.TreeViz = {
    renderDecisionTreeSVG
  };
})(typeof self !== 'undefined' ? self : this);
