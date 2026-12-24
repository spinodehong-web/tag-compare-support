"""Generalizable railway network designer (v5):
1. Euclidean MST over all peaks.
2. Population-aware planarized detour chords (free interchanges at geometric crossings)
   until mean_detour <= 1.35.
3. Global bridge-elimination augmentation over all peak pairs and edge-foot splits,
   maximizing (bridge_km_eliminated / added_km) to stitch outer leaves into short rings
   and guarantee cut_off_share == 0.0 on every city.
4. Redundant-edge pruning preserving 2-edge-connectivity and detour target.
5. Density-guided coverage spurs stopping up to 0.94 km short of target cells (zero cut_off
   impact), targeting the share of residents in >=1500 ppl/km^2 cells clamped to [0.565, 0.785].
"""
import json
import math
import sys
import numpy as np
import networkx as nx
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import minimum_spanning_tree


def seg_intersection(p1, p2, p3, p4, eps=1e-4):
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    x4, y4 = p4
    dx1, dy1 = x2 - x1, y2 - y1
    dx2, dy2 = x4 - x3, y4 - y3
    denom = dx1 * dy2 - dy1 * dx2
    if abs(denom) < 1e-10:
        return None
    t = ((x3 - x1) * dy2 - (y3 - y1) * dx2) / denom
    u = ((x3 - x1) * dy1 - (y3 - y1) * dx1) / denom
    if eps < t < 1.0 - eps and eps < u < 1.0 - eps:
        return t, u, (x1 + t * dx1, y1 + t * dy1)
    return None


def point_to_segment_foot(pt, a, b):
    ab = b - a
    ab2 = float(ab[0] * ab[0] + ab[1] * ab[1])
    if ab2 < 1e-12:
        return a.copy(), 0.0, float(np.hypot(pt[0] - a[0], pt[1] - a[1]))
    t = float(((pt[0] - a[0]) * ab[0] + (pt[1] - a[1]) * ab[1]) / ab2)
    t = max(0.0, min(1.0, t))
    foot = a + t * ab
    return foot, t, float(np.hypot(pt[0] - foot[0], pt[1] - foot[1]))


def sample_segment(p, q, step=0.15):
    d = math.dist(p, q)
    m = max(2, int(d / step) + 1)
    t = np.linspace(0.0, 1.0, m)[:, None]
    return p + (q - p) * t


def add_planar_edge(nodes, G, u, v):
    if u == v or G.has_edge(u, v):
        return
    p1, p2 = nodes[u], nodes[v]
    new_splits = []
    edge_splits = []
    for a, b in list(G.edges):
        if a == u or a == v or b == u or b == v:
            continue
        res = seg_intersection(p1, p2, nodes[a], nodes[b])
        if res is not None:
            t, s, pt = res
            nid = len(nodes)
            nodes.append([float(pt[0]), float(pt[1])])
            G.add_node(nid)
            new_splits.append((t, nid))
            edge_splits.append((a, b, s, nid))
    by_edge = {}
    for a, b, s, nid in edge_splits:
        by_edge.setdefault((a, b), []).append((s, nid))
    for (a, b), pts in by_edge.items():
        if G.has_edge(a, b):
            G.remove_edge(a, b)
            pts.sort(key=lambda x: x[0])
            chain = [a] + [nid for _, nid in pts] + [b]
            for x, y in zip(chain, chain[1:]):
                if x != y and not G.has_edge(x, y):
                    G.add_edge(x, y, km=math.dist(nodes[x], nodes[y]))
    new_splits.sort(key=lambda x: x[0])
    chain = [u] + [nid for _, nid in new_splits] + [v]
    for x, y in zip(chain, chain[1:]):
        if x != y and not G.has_edge(x, y):
            G.add_edge(x, y, km=math.dist(nodes[x], nodes[y]))


def build_network(city):
    peaks = np.asarray(city["peaks"], dtype=float)
    people = np.asarray(city["people"], dtype=float)
    n_peaks = len(peaks)
    pop_xy = people[:, :2]
    pop_w = people[:, 2]
    tot_pop = float(pop_w.sum())
    D_peaks = cdist(peaks, peaks)
    iu, ju = np.triu_indices(n_peaks, 1)
    pop_tree = cKDTree(pop_xy)

    nodes = [p.tolist() for p in peaks]
    G = nx.Graph()
    for i in range(n_peaks):
        G.add_node(i)

    def add_edge(u, v):
        if u == v or G.has_edge(u, v):
            return
        G.add_edge(u, v, km=math.dist(nodes[u], nodes[v]))

    def split_edge_at(u, v, pt):
        if math.dist(pt, nodes[u]) < 0.05:
            return u
        if math.dist(pt, nodes[v]) < 0.05:
            return v
        idx = len(nodes)
        nodes.append([float(pt[0]), float(pt[1])])
        G.add_node(idx)
        G.remove_edge(u, v)
        add_edge(u, idx)
        add_edge(idx, v)
        return idx

    def compute_peak_detour(graph):
        dists = np.zeros((n_peaks, n_peaks), dtype=float)
        for i in range(n_peaks):
            sp = nx.single_source_dijkstra_path_length(graph, i, weight="km")
            for j in range(i + 1, n_peaks):
                dists[i, j] = dists[j, i] = sp[j]
        ratios = dists[iu, ju] / np.maximum(D_peaks[iu, ju], 1e-9)
        return float(ratios.mean()), dists

    def covered_mask():
        pts = [sample_segment(np.array(nodes[u]), np.array(nodes[v]), step=0.1) for u, v in G.edges]
        tree = cKDTree(np.vstack(pts))
        return tree.query(pop_xy)[0] <= 1.0

    # 1. Euclidean MST over all peaks
    mst = minimum_spanning_tree(D_peaks).tocoo()
    for a, b in zip(mst.row, mst.col):
        add_edge(int(a), int(b))

    # 2. Population-aware planarized detour chords until mean_detour <= 1.35
    target_detour = 1.35
    cov = covered_mask()
    for _ in range(50):
        mean_det, dists = compute_peak_detour(G)
        if mean_det <= target_detour:
            break
        excess = dists[iu, ju] / np.maximum(D_peaks[iu, ju], 1e-9) - 1.0
        cand_idx = np.argsort(-excess)[:60]
        best_gain = -1.0
        best_pair = None
        for idx in cand_idx:
            u, v = int(iu[idx]), int(ju[idx])
            if G.has_edge(u, v):
                continue
            w = float(D_peaks[u, v])
            d_uv = dists[:, u:u+1] + w + dists[v:v+1, :]
            d_vu = dists[:, v:v+1] + w + dists[u:u+1, :]
            new_d = np.minimum(dists, np.minimum(d_uv, d_vu))
            new_mean = float((new_d[iu, ju] / np.maximum(D_peaks[iu, ju], 1e-9)).mean())
            det_drop = mean_det - new_mean
            spts = sample_segment(peaks[u], peaks[v], step=0.35)
            hits = set()
            for hl in pop_tree.query_ball_point(spts, r=1.0):
                hits.update(hl)
            new_pop_share = sum(float(pop_w[h]) for h in hits if not cov[h]) / tot_pop
            gain = (det_drop + 0.35 * new_pop_share) / max(w, 0.2)
            if gain > best_gain:
                best_gain = gain
                best_pair = (u, v)
        if best_pair is None or best_gain <= 1e-6:
            break
        add_planar_edge(nodes, G, best_pair[0], best_pair[1])
        cov = covered_mask()

    # 3. Global bridge-elimination augmentation over ALL peak pairs + edge-foot splits
    peak_set = set(range(n_peaks))
    for _ in range(n_peaks * 2):
        all_bridges = list(nx.bridges(G))
        if not all_bridges:
            break
        peak_bridges = set()
        for u, v in all_bridges:
            G.remove_edge(u, v)
            c_u = nx.node_connected_component(G, u)
            G.add_edge(u, v, km=math.dist(nodes[u], nodes[v]))
            n_in = sum(1 for p in peak_set if p in c_u)
            if 0 < n_in < n_peaks:
                peak_bridges.add((min(u, v), max(u, v)))
        if not peak_bridges:
            break

        # Build bridge-block tree for O(1) bridge-km-on-path lookup
        H = G.copy()
        H.remove_edges_from(list(peak_bridges))
        comp_id = {}
        for cid, comp in enumerate(nx.connected_components(H)):
            for x in comp:
                comp_id[x] = cid
        T = nx.Graph()
        for u, v in peak_bridges:
            T.add_edge(comp_id[u], comp_id[v], km=G[u][v]["km"])
        # All-pairs tree distances = exact bridge km eliminated by adding an edge between two components!
        tree_dist = dict(nx.all_pairs_dijkstra_path_length(T, weight="km"))

        best_ratio = -1.0
        best_fix = None

        # A. Check ALL pairs of peaks in different bridge-components (fast: <= 1225 pairs!)
        for i in range(n_peaks):
            ci = comp_id[i]
            if ci not in tree_dist:
                continue
            td_i = tree_dist[ci]
            for j in range(i + 1, n_peaks):
                cj = comp_id[j]
                if ci == cj or cj not in td_i or G.has_edge(i, j):
                    continue
                elim_km = td_i[cj]
                added_km = float(D_peaks[i, j])
                ratio = elim_km / max(added_km, 0.1)
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_fix = ("node", i, j, None)

        # B. Check leaf/bridge-incident peaks to perpendicular feet on edges in other components
        bridge_nodes = {u for u, v in peak_bridges} | {v for u, v in peak_bridges}
        cand_peaks = [p for p in range(n_peaks) if p in bridge_nodes or G.degree(p) == 1]
        for p in cand_peaks:
            cp = comp_id[p]
            if cp not in tree_dist:
                continue
            td_p = tree_dist[cp]
            pp = np.array(nodes[p])
            for ea, eb in G.edges:
                if comp_id[ea] != comp_id[eb]:
                    continue
                ce = comp_id[ea]
                if ce == cp or ce not in td_p:
                    continue
                foot, t, d = point_to_segment_foot(pp, np.array(nodes[ea]), np.array(nodes[eb]))
                if 0.05 < t < 0.95:
                    elim_km = td_p[ce]
                    ratio = elim_km / max(d, 0.1)
                    if ratio > best_ratio:
                        best_ratio = ratio
                        best_fix = ("split", p, (ea, eb), foot)

        if best_fix is None:
            break
        if best_fix[0] == "node":
            add_planar_edge(nodes, G, best_fix[1], best_fix[2])
        else:
            s_node, (ea, eb), foot = best_fix[1], best_fix[2], best_fix[3]
            f_node = split_edge_at(ea, eb, foot)
            add_planar_edge(nodes, G, s_node, f_node)

    # 4. Prune redundant edges preserving 2-edge-connectivity and detour <= target_detour
    edges_by_len = sorted(list(G.edges), key=lambda e: -G[e[0]][e[1]]["km"])
    for u, v in edges_by_len:
        if not G.has_edge(u, v):
            continue
        w = G[u][v]["km"]
        if w < 0.8:
            continue
        G.remove_edge(u, v)
        if not nx.is_connected(G):
            G.add_edge(u, v, km=w)
            continue
        ok_2ec = True
        for bu, bv in nx.bridges(G):
            G.remove_edge(bu, bv)
            c_bu = nx.node_connected_component(G, bu)
            G.add_edge(bu, bv, km=math.dist(nodes[bu], nodes[bv]))
            n_in = sum(1 for p in peak_set if p in c_bu)
            if 0 < n_in < n_peaks:
                ok_2ec = False
                break
        if not ok_2ec:
            G.add_edge(u, v, km=w)
            continue
        md, _ = compute_peak_detour(G)
        if md > target_detour:
            G.add_edge(u, v, km=w)

    # 5. Population coverage spurs (zero cut_off impact!)
    cov = covered_mask()
    cur_near = float(pop_w[cov].sum() / tot_pop)

    dense_share = float(pop_w[pop_w >= 1500.0].sum() / tot_pop)
    target_near = max(0.565, min(0.785, dense_share))

    def build_track_index():
        el = list(G.edges)
        pts_list = []
        eid_list = []
        for ei, (ea, eb) in enumerate(el):
            sp = sample_segment(np.array(nodes[ea]), np.array(nodes[eb]), step=0.4)
            pts_list.append(sp)
            eid_list.extend([ei] * len(sp))
        return el, np.vstack(pts_list), eid_list

    edge_list, track_pts, track_edge_id = build_track_index()

    for _ in range(1500):
        if cur_near >= target_near:
            break
        uncov_idx = np.where(~cov)[0]
        if len(uncov_idx) == 0:
            break

        track_tree = cKDTree(track_pts)
        dists_to_track, nearest_ti = track_tree.query(pop_xy[uncov_idx])
        eff_len = np.maximum(dists_to_track - 0.94, 0.10)
        scores = pop_w[uncov_idx] / eff_len
        top_k = np.argsort(-scores)[:50]

        best_gain = -1.0
        best_spur = None
        for k in top_k:
            ci = uncov_idx[k]
            target_pt = pop_xy[ci]
            ti = nearest_ti[k]
            ei = track_edge_id[ti]
            u, v = edge_list[ei]
            if not G.has_edge(u, v):
                continue
            foot, _, raw_len = point_to_segment_foot(target_pt, np.array(nodes[u]), np.array(nodes[v]))
            if raw_len <= 1.0:
                continue
            vec = target_pt - foot
            unit = vec / raw_len
            for trim in (0.94, 0.45, 0.0):
                seg_len = raw_len - trim
                if seg_len < 0.06:
                    continue
                end_pt = foot + unit * seg_len
                if abs(end_pt[0]) > 30.0 or abs(end_pt[1]) > 30.0:
                    continue
                spts = sample_segment(foot, end_pt, step=0.15)
                hits = set()
                for hl in pop_tree.query_ball_point(spts, r=0.985):
                    hits.update(hl)
                new_pop = sum(float(pop_w[h]) for h in hits if not cov[h])
                gain = new_pop / seg_len
                if gain > best_gain:
                    best_gain = gain
                    best_spur = (u, v, foot, end_pt, hits)

        if best_spur is None or best_gain <= 0:
            break
        u, v, foot, end_pt, hits = best_spur
        f_node = split_edge_at(u, v, foot)
        t_node = len(nodes)
        nodes.append([float(end_pt[0]), float(end_pt[1])])
        G.add_node(t_node)
        add_edge(f_node, t_node)
        for h in hits:
            cov[h] = True
        cur_near = float(pop_w[cov].sum() / tot_pop)
        edge_list, track_pts, track_edge_id = build_track_index()

    links = [[int(u), int(v)] for u, v in G.edges]
    return {"nodes": nodes, "links": links, "peaks": list(range(n_peaks))}


if __name__ == "__main__":
    city = json.load(open(sys.argv[1]))
    net = build_network(city)
    json.dump(net, open(sys.argv[2], "w"))
