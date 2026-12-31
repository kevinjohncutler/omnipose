"""Graph route of target generation (core/affinity_warp.py): the affinity graph is augmented directly.

Where the pixel grid is preserved the result must equal omnipose's own label-and-link affinity bit for bit; through the real
augmentation both routes must see the same crops; and the dataset must hand the train loop the same target layout."""
import numpy as np
import pytest
import torch

from omnipose.core import affinity_warp as aw
from omnipose.core.affinity import compute_affinity_gpu
from omnipose.transforms import augment as aug

STEPS_NP = np.array(aw.STEPS)


def _scene():
    """A hairpin whose arms touch (3 linked pieces), two separate touching blocks, and a lone disk."""
    lab = np.zeros((96, 112), np.int32)
    lab[20:26, 20:70] = 1; lab[26:32, 20:70] = 3; lab[20:32, 70:78] = 2          # self-contact along rows 25 | 26
    lab[50:72, 24:56] = 4; lab[50:72, 56:84] = 5                                 # two objects in contact
    yy, xx = np.mgrid[:96, :112]; lab[(yy - 80) ** 2 + (xx - 96) ** 2 < 49] = 6
    return lab, {(1, 2), (2, 3)}


def _ref(lab, links):
    return compute_affinity_gpu(torch.from_numpy(np.ascontiguousarray(lab)).long(), STEPS_NP, links=links).numpy()


def _warp(reach, yp, xp, K=3):
    Rp = torch.from_numpy(reach[:, yp, xp])
    aff, fg = aw.warp_affinity(Rp[None], torch.from_numpy(yp.astype(np.int32))[None], torch.from_numpy(xp.astype(np.int32))[None], K)
    return aff[:, 0].numpy(), fg[0].numpy()


@pytest.mark.parametrize("K", [1, 2, 3])
def test_fast_reach_equals_hop_table(K):
    lab, links = _scene(); G = aw.source_graph(lab, links)
    assert np.array_equal(aw._reach_fast(G, lab > 0, K), aw._reach_planes(G, lab > 0, K))


@pytest.mark.parametrize("K", [1, 3, 4, 5, 6])
def test_row_reach_equals_hop_table(K):
    lab, links = _scene(); G = aw.source_graph(lab, links)
    assert np.array_equal(aw._reach_rows(G, lab > 0, K), aw._reach_planes(G, lab > 0, K))


def test_self_contact_is_in_the_graph():
    lab, links = _scene(); G = aw.source_graph(lab, links); down = aw.STEPS.index((1, 0))
    assert not G[down, 25, 30] and G[down, 24, 30] and G[aw.STEPS.index((0, 1)), 25, 69]      # cut across the arms, joined at the bend


def test_identity_and_flips_are_bit_exact():
    lab, links = _scene(); reach = aw.build_reach(lab, links, K=3); H, W = lab.shape
    yy, xx = np.mgrid[:H, :W]
    for fy, fx in [(False, False), (True, False), (False, True), (True, True)]:
        y = yy[::-1] if fy else yy; x = xx[:, ::-1] if fx else xx
        aff, fg = _warp(reach, np.ascontiguousarray(y), np.ascontiguousarray(x))
        lw = lab[y, x]
        assert np.array_equal(fg, lw > 0) and np.array_equal(aff, _ref(lw, links))


def test_quarter_turn_and_integer_shift_are_bit_exact():
    lab, links = _scene(); reach = aw.build_reach(lab, links, K=3); H, W = lab.shape
    yy, xx = np.mgrid[:W, :H]                    # output (W, H): source row = W-1-x... a 90 degree turn of the grid
    y, x = np.ascontiguousarray(xx[:, ::-1]), np.ascontiguousarray(yy)
    aff, fg = _warp(reach, y, x); lw = lab[y, x]
    assert np.array_equal(aff, _ref(lw, links))
    yy, xx = np.mgrid[:64, :64]; y, x = yy + 10, xx + 17      # a crop
    aff, fg = _warp(reach, y, x); lw = lab[y, x]
    assert np.array_equal(aff, _ref(lw, links))


def test_downscale_keeps_the_contact_and_the_object():
    """Every other pixel (scale 0.5): the arms stay separate across the contact and joined through the bend."""
    lab, links = _scene(); reach = aw.build_reach(lab, links, K=3)
    yy, xx = np.mgrid[:48, :56]; y, x = yy * 2, xx * 2
    aff, fg = _warp(reach, y, x); down = aw.STEPS.index((1, 0)); right = aw.STEPS.index((0, 1))
    assert fg[12, 15] and fg[13, 15] and not aff[down, 12, 15]          # rows 24 | 26 of the source: across the contact
    assert aff[right, 12, 15] and aff[right, 13, 15] and aff[down, 11, 15]
    assert aff[down, 12, 36]                                            # inside the bend piece the arms are one


def test_host_and_device_crop_paths_agree():
    lab, links = _scene(); reach = aw.build_reach(lab, links, K=3); tyx = (64, 64)
    th = 0.6; M_inv = np.diag([1 / 0.8, 1 / 1.1]) @ np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    offset = 0.5 * np.array(lab.shape) - M_inv @ (0.5 * np.array(tyx))
    Rn, yn, xn = aw.crop_sources_numpy(reach, M_inv, tyx, offset, "constant", interp="nearest")
    win, origin, s_win = aug._crop_window(M_inv, offset, lab.shape, tyx, "constant")
    grid = aug._build_grid_nd(M_inv, offset, s_win, tyx, torch.device("cpu"), origin=origin)
    Rt, yt, xt = aw.crop_sources_torch(torch.from_numpy(np.ascontiguousarray(reach[(slice(None),) + win])), grid, "zeros", interp="nearest")
    same = (Rn == Rt.numpy()).all(0)
    assert same.mean() > 0.97          # the two samplers round ties differently on a few pixels


def _batch(reach=None, device=None, seed=3, interp="nearest", K=3):
    lab, links = _scene(); img = (lab > 0).astype(np.float32)[None] + 0.1
    np.random.seed(seed); torch.manual_seed(seed)
    X = [img] * 4; Y = [lab] * 4
    return aug.random_rotate_and_resize(X, Y, scale_range=1.5, tyx=(64, 64), nchan=1, device=device,
                                        reach=None if reach is None else [reach] * 4, reach_K=K, reach_interp=interp), links


@pytest.mark.parametrize("device", [None, torch.device("cpu")], ids=["host", "device"])
def test_real_augmentation_same_crops_both_routes(device):
    lab, links = _scene(); reach = aw.build_reach(lab, links, K=3)
    (_, lbl, _, _), _ = _batch(None, device); (_, src, _, _), _ = _batch(reach, device)
    assert isinstance(src, aw.GraphSources) and tuple(src.Rp.shape) == (4, 1, 64, 64)
    lbl = lbl.cpu().numpy() if isinstance(lbl, torch.Tensor) else lbl
    s = src.to(torch.device("cpu")); aff, fg = aw.warp_affinity(s.Rp, s.yp, s.xp, s.K)
    assert np.array_equal(fg.numpy(), lbl > 0)                          # the same crops, pixel for pixel
    ref = np.stack([_ref(l.astype(np.int64), links) for l in lbl], 1)   # label route (mode filtered labels)
    nb = aw.NB
    assert (aff.numpy()[nb] != ref[nb]).mean() < 0.02


def test_dataset_hands_over_graph_targets():
    from omnipose.data.train import train_set
    lab, links = _scene(); img = (lab > 0).astype(np.float32)[None] + 0.1; dev = torch.device("cpu")
    kw = dict(dim=2, nchan=1, nclasses=3, tyx=(64, 64), scale_range=1.5, omni=True, affinity_field=False, device=dev,
              allow_blank_masks=False, do_rescale=False, diam_train=None, diam_mean=30.)
    out = {}
    for name, g, clean in (("labels", False, "none"), ("graph", True, "none"), ("clean", True, "fg")):
        ds = train_set([img] * 4, [lab] * 4, [links] * 4, graph_aug=g, graph_clean=clean, graph_interp="nearest", **kw)
        np.random.seed(5); torch.manual_seed(5)
        imgi, masks, lk, inds = ds[[0, 1, 2, 3]]
        x, lbl = ds.compute_flows_gpu(imgi, masks, lk, dev)
        assert lbl.shape == (4, 2 + 3 + 2, 64, 64) and torch.isfinite(lbl).all()
        out[name] = lbl
    assert torch.equal(out["labels"][:, 1], out["graph"][:, 1])                       # same foreground
    assert (out["labels"][:, 2] != out["graph"][:, 2]).float().mean() < 0.02          # boundary
    both = out["graph"][:, 1] > 0
    assert (out["labels"][:, 3] - out["graph"][:, 3]).abs()[both].mean() < 0.1        # distance field
    # cleanup (default "fg"): only deletes foreground, and little of it
    fg0, fg1 = out["graph"][:, 1] > 0, out["clean"][:, 1] > 0
    assert not (fg1 & ~fg0).any() and 0 < (fg0 & ~fg1).float().sum() < 0.05 * fg0.float().sum()


def test_cleanup_leaves_no_loose_pixel():
    """With clean="fg" every remaining foreground pixel is connected to at least one other foreground pixel in the frame."""
    lab, links = _scene(); reach = aw.build_reach(lab, links, K=3)
    (_, src, _, _), _ = _batch(reach, torch.device("cpu"))
    r = aw.graph_to_flows_batch(src, torch.device("cpu"), clean="fg"); r0 = aw.graph_to_flows_batch(src, torch.device("cpu"), clean="none")
    fg = (r.labels > 0).view(4, 64, 64); s = src.to(torch.device("cpu")); aff, f0 = aw.warp_affinity(s.Rp, s.yp, s.xp, s.K)
    cl, _ = aw.despur(aff, f0, max_iter=aw.CLEAN_ROUNDS)
    inside = torch.stack([cl[k] & aw._at(f0, *aw.STEPS[k]) for k in aw.NB]).any(0)
    assert torch.equal(fg, f0 & inside) and (r0.labels > 0).sum() > (r.labels > 0).sum()


def test_window_from_scale_range():
    assert aw.required_window(1.5, 1.0) == 3 and aw.required_window(2.0, 1.0) == 3 and aw.required_window(1.5, 2.0) == 5


# ----------------------------------------------------------------------------- spur cleanup
def _ref_despur(aff, fg):
    """The main pipeline's own cleanup (affinity._despur, sparse format) on a dense (9, H, W) graph."""
    from omnipose.core.affinity import _despur
    from omnipose import utils
    steps, inds = utils.kernel_setup(2)[:2]
    H, W = fg.shape; ys, xs = np.nonzero(fg); npix = len(ys); im = -np.ones((H, W), np.int64); im[ys, xs] = np.arange(npix)
    neigh = -np.ones((9, npix), np.int64)
    for k, (dy, dx) in enumerate(aw.STEPS):
        ty, tx = ys + dy, xs + dx; ok = (ty >= 0) & (ty < H) & (tx >= 0) & (tx < W); neigh[k, ok] = im[ty[ok], tx[ok]]
    connect = aff[:, ys, xs].copy()
    out = _despur(connect, neigh, np.arange(npix), steps, np.array([0, 1, 2, 3, 5, 6, 7, 8]), np.array(inds[1]), np.array(inds[2]), 2)
    dense = np.zeros_like(aff); dense[:, ys, xs] = out
    return dense


def _spur_cases():
    rng = np.random.default_rng(0); lab, links = _scene(); cases = []
    lab = np.pad(lab, 3)                                                        # nothing touches the frame
    lab[40:41, 100:112] = 7; lab[45:52, 108:109] = 8                            # 1 px lines
    lab[60:66, 96:104] = 9; lab[62, 104:107] = 9; lab[59, 99] = 9               # a block with a 1 px spur and a 1 px bump
    for k in range(9, 16): lab[70 + k, 90 + k] = 10                             # a diagonal 1 px line
    G = aw.source_graph(lab, links); fg = lab > 0; cases.append((G, fg))
    for frac in (0.01, 0.05):                                                   # random symmetric cuts: holes and ragged edges
        A = G.copy()
        for k in aw.NB[:4]:
            dy, dx = aw.STEPS[k]; ko = aw.STEPS.index((-dy, -dx)); cut = (rng.random(fg.shape) < frac) & A[k]
            A[k] &= ~cut; ys, xs = np.nonzero(cut); A[ko, ys + dy, xs + dx] = False
        cases.append((A, fg))
    yy, xx = np.mgrid[:lab.shape[0] // 2, :lab.shape[1] // 2]                    # a downscaled warp: thin parts become 1 px wide
    reach = aw.build_reach(lab, links, K=3); aff, f2 = _warp(reach, yy * 2, xx * 2)
    aff = np.pad(aff, ((0, 0), (2, 2), (2, 2))); f2 = np.pad(f2, 2)
    for k in aw.NB:                                                             # the padded frame has no self-connections
        dy, dx = aw.STEPS[k]; nb = np.zeros_like(f2); H, W = f2.shape
        nb[max(0, -dy):H - max(0, dy), max(0, -dx):W - max(0, dx)] = f2[max(0, dy):H + min(0, dy), max(0, dx):W + min(0, dx)]; aff[k] &= nb
    cases.append((aff, f2))
    return cases


@pytest.mark.parametrize("case", range(4))
def test_despur_equals_main_pipeline(case):
    A, fg = _spur_cases()[case]
    ref = _ref_despur(A, fg)
    got, rounds = aw.despur(torch.from_numpy(A)[:, None], torch.from_numpy(fg)[None])
    assert np.array_equal(got[:, 0].numpy(), ref)
    assert (ref != A).any()                    # the case really has spurs to clean


def test_despur_isolates_thin_lines_and_keeps_bodies():
    A, fg = _spur_cases()[0]; got, _ = aw.despur(torch.from_numpy(A)[:, None], torch.from_numpy(fg)[None]); got = got[:, 0].numpy()
    assert not got[:, 40, 105].any() and not got[:, 48, 108].any()             # the 1 px lines are fully cut
    assert not got[:, 62, 105].any() and A[:, 62, 105].any()                   # and the block's 1 px spur
    assert got[:, 63, 100].sum() == 8                                          # the block's interior is untouched
    assert np.array_equal(got[:, 23:35, 23:81], A[:, 23:35, 23:81])            # so is the hairpin, self-contact included


# ----------------------------------------------------------------------------- coverage-vote interpolation
def _coords(shape, dy=0.0, dx=0.0, scale=1.0, theta=0.0, src_shape=None):
    """Source coordinates of an output grid: rotation by theta and scale about the source center, then a shift."""
    H, W = shape; oy, ox = torch.meshgrid(torch.arange(H, dtype=torch.float64), torch.arange(W, dtype=torch.float64), indexing="ij")
    if src_shape is None: return oy + dy, ox + dx
    cy, cx = 0.5 * (H - 1), 0.5 * (W - 1); c, sn = np.cos(theta) / scale, np.sin(theta) / scale
    return c * (oy - cy) - sn * (ox - cx) + 0.5 * (src_shape[0] - 1) + dy, sn * (oy - cy) + c * (ox - cx) + 0.5 * (src_shape[1] - 1) + dx


def _graph(src, K):
    aff, fg = aw.warp_affinity(src[0][None], src[1][None], src[2][None], K); return aff[:, 0], fg[0]


@pytest.mark.parametrize("pad", ["zeros", "border", "reflection"])
def test_vote_on_whole_pixel_shifts_is_the_nearest_pull_back(pad):
    lab, links = _scene(); K = 4; reach = aw.build_reach(lab, links, K=K); R = torch.from_numpy(reach); h, w = lab.shape
    mode = {"zeros": "constant", "border": "edge", "reflection": "reflect"}[pad]
    for dy, dx in ((0, 0), (9, -14), (-30, 41)):
        uy, ux = _coords((h, w), dy, dx); aff, fg = _graph(aw.vote_sources(R, uy, ux, K, pad), K)
        m = 48; big = np.pad(lab, m, mode=mode); lw = big[m + dy:m + dy + h, m + dx:m + dx + w]
        assert np.array_equal(fg.numpy(), lw > 0)
        if pad == "zeros":      # the shifted labels are a plain crop: omnipose's own graph, bit for bit
            assert np.array_equal(aff.numpy(), _ref(np.ascontiguousarray(lw), links))


def test_vote_threshold_and_owner():
    """Hand cases on one 2 x 2 block, sampled at (0.4, 0.4): weights 0.36, 0.24, 0.24, 0.16."""
    K = 4; at = lambda lab, links=None: aw.vote_sources(torch.from_numpy(aw.build_reach(np.array(lab, np.int32), links, K=K)),
                                                         torch.full((1, 1), 0.4, dtype=torch.float64), torch.full((1, 1), 0.4, dtype=torch.float64), K)
    cb = K * (2 * K + 1) + K; is_fg = lambda r: bool((r[0][cb // aw.BITS_PER_WORD, 0, 0] >> (cb % aw.BITS_PER_WORD)) & 1)
    assert not is_fg(at([[1, 0], [0, 0]]))                                  # a bump covering 0.36: background
    r = at([[0, 1], [1, 1]]); assert is_fg(r) and (int(r[1]), int(r[2])) == (0, 1)      # a notch covered 0.64: filled, from the heaviest corner
    r = at([[1, 2], [0, 2]]); assert is_fg(r) and (int(r[1]), int(r[2])) == (0, 1)      # contact: B has 0.40 against A's 0.36
    r = at([[1, 2], [0, 2]], {(1, 2)}); assert (int(r[1]), int(r[2])) == (0, 0)         # the same pixels linked: one group, heaviest corner
    r = at([[1, 0], [0, 1]]); assert is_fg(r) and (int(r[1]), int(r[2])) == (0, 0)      # diagonal neighbors of one cell vote together (0.52)
    r = at([[1, 0], [0, 2]]); assert is_fg(r) and (int(r[1]), int(r[2])) == (0, 0)      # two cells at a corner: coverage counts both (0.52); the heavier owns it


def test_batched_vote_equals_per_crop_and_flips_commute():
    lab, links = _scene(); K = 4; reach = aw.build_reach(lab, links, K=K); dev = torch.device("cpu"); tyx = (64, 64); crops, single = [], []
    for i, (th, sc, mode) in enumerate(((0.6, 0.8, "constant"), (2.1, 1.3, "mirror"), (4.0, 0.7, "mirror"), (0.2, 1.0, "constant"))):
        M_inv = np.diag([1 / sc, 1 / (sc * 1.1)]) @ np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        offset = 0.5 * np.array(lab.shape) - M_inv @ (0.5 * np.array(tyx))
        win, origin, s_win = aug._crop_window(M_inv, offset, lab.shape, tyx, mode)
        grid = aug._build_grid_nd(M_inv, offset, s_win, tyx, dev, origin=origin); pad = aug._SCIPY_TO_TORCH_PAD[mode]
        R = torch.from_numpy(np.ascontiguousarray(reach[(slice(None),) + win]))
        lazy = aw.crop_sources_torch(R, grid, pad, K=K, interp="vote"); assert isinstance(lazy, aw.LazyVote)
        if i % 2: lazy = aw.flip_sources(lazy, 1)
        crops.append(lazy)
        h, w = R.shape[1:]; ux = (grid[0, ..., 0] + 1) * (0.5 * (w - 1)); uy = (grid[0, ..., 1] + 1) * (0.5 * (h - 1))
        one = aw.vote_sources(R, uy, ux, K, pad); single.append(aw.flip_sources(one, 1) if i % 2 else one)
        # host path, same crop: the two differ only where float32 and float64 coordinates round a tie differently
        host = aw.crop_sources_numpy(reach, M_inv, tyx, offset, mode, K=K, interp="vote")
        fh = _graph(tuple(torch.from_numpy(np.ascontiguousarray(a)) for a in host), K)[1]; assert (fh != _graph(one, K)[1]).float().mean() < 0.01
    src = aw.GraphSources.stack(crops, K); aff, fg = aw.warp_affinity(src.Rp, src.yp, src.xp, K)
    for i, one in enumerate(single):
        a1, f1 = _graph(one, K); assert torch.equal(a1, aff[:, i]) and torch.equal(f1, fg[i])


def _components(lab, links):
    """Object id per pixel: labels merged through their links."""
    root = {int(v): int(v) for v in np.unique(lab)}
    def top(v):
        while root[v] != v: v = root[v]
        return v
    for a, b in links: root[top(a)] = top(b)
    return np.vectorize(lambda v: top(int(v)))(lab)


def test_vote_and_redecide_never_join_objects_and_leave_no_spur():
    lab, links = _scene(); K = 4; R = torch.from_numpy(aw.build_reach(lab, links, K=K)); comp = _components(lab, links)
    rng = np.random.default_rng(0); crops = []
    for _ in range(12):
        uy, ux = _coords((80, 80), rng.uniform(-6, 6), rng.uniform(-6, 6), rng.uniform(0.67, 1.5), rng.uniform(0, 2 * np.pi), lab.shape)
        crops.append(aw.vote_sources(R, uy, ux, K, "zeros"))
    Rp, yp, xp = (torch.stack([c[i] for c in crops]) for i in range(3))
    a0, f0 = aw.warp_affinity(Rp, yp, xp, K); c0 = torch.from_numpy(comp)[yp.long(), xp.long()]
    aff, fg, (n_del, n_mov, n_fill) = aw.redecide(Rp, yp, xp, K, count=True)      # changes the sources in place
    assert n_del + n_mov + n_fill > 0
    # the graph the re-decide step returns is the graph of its sources (the local refresh is exact), minus pixels deleted as loose
    a1, f1 = aw.warp_affinity(Rp, yp, xp, K); loose = f1 & ~fg
    assert torch.equal(fg | loose, f1) and torch.equal(aff, a1 & ~loose.unsqueeze(0)) and loose.sum() <= 2
    for A, F_, c in ((a0, f0, c0), (aff, fg, torch.from_numpy(comp)[yp.long(), xp.long()])):
        for k in aw.NB:
            dy, dx = aw.STEPS[k]; q = torch.roll(c, shifts=(-dy, -dx), dims=(1, 2)); inner = aw._at(torch.ones_like(F_), dy, dx)
            assert not (A[k] & inner & (c != q)).any()                              # a connection never joins two objects
    # the self-contact of the hairpin (source rows 25 | 26, columns 20..69) is never bridged by a single connection
    sy, sx = yp.long(), xp.long(); arm = (sx < 66) & (sx >= 20)
    for k in aw.NB:
        dy, dx = aw.STEPS[k]; qy, qx = torch.roll(sy, (-dy, -dx), (1, 2)), torch.roll(sx, (-dy, -dx), (1, 2)); inner = aw._at(torch.ones_like(fg), dy, dx)
        across = (((sy <= 25) & (sy >= 20) & (qy >= 26) & (qy < 32)) | ((qy <= 25) & (qy >= 20) & (sy >= 26) & (sy < 32))) & arm & (qx < 66) & (qx >= 20)
        assert not (aff[k] & inner & across).any()
    face = aff[aw._CARDINAL].sum(0); spur0 = (f0 & (a0[aw._CARDINAL].sum(0) < 2)).sum(); spur1 = (fg & (face < 2)).sum()
    assert spur1 <= 0.1 * spur0 + 2 and not (fg & ~(aff[aw.NB] & torch.stack([aw._at(fg, *aw.STEPS[k]) for k in aw.NB])).any(0)).any()


def test_redecide_opens_no_hole_in_a_contact():
    """A pixel the re-decide step deletes always has a background neighbor (or sits on the frame): contacts stay closed."""
    lab, links = _scene(); K = 4; R = torch.from_numpy(aw.build_reach(lab, links, K=K)); rng = np.random.default_rng(1); crops = []
    for _ in range(12):
        uy, ux = _coords((80, 80), rng.uniform(-6, 6), rng.uniform(-6, 6), rng.uniform(0.67, 1.5), rng.uniform(0, 2 * np.pi), lab.shape)
        crops.append(aw.vote_sources(R, uy, ux, K, "zeros"))
    Rp, yp, xp = (torch.stack([c[i] for c in crops]) for i in range(3)); _, f0 = aw.warp_affinity(Rp, yp, xp, K)
    _, fg, _ = aw.redecide(Rp, yp, xp, K)
    deleted = f0 & ~fg; near_bg = torch.stack([~aw._at(f0, *aw.STEPS[k]) for k in aw.NB]).any(0)      # background, or outside the frame
    assert deleted.any() and not (deleted & ~near_bg).any()


def test_dataset_default_is_vote_and_support_rule():
    from omnipose.data.train import train_set
    lab, links = _scene(); img = (lab > 0).astype(np.float32)[None] + 0.1; dev = torch.device("cpu")
    kw = dict(dim=2, nchan=1, nclasses=3, tyx=(64, 64), scale_range=1.5, omni=True, affinity_field=False, device=dev,
              allow_blank_masks=False, do_rescale=False, diam_train=None, diam_mean=30.)
    ds = train_set([img] * 4, [lab] * 4, [links] * 4, graph_aug=True, **kw)
    assert ds.graph_interp == "vote" and ds._reach_K == aw.required_window(1.5, 1.0) + 1
    np.random.seed(5); torch.manual_seed(5); imgi, masks, lk, inds = ds[[0, 1, 2, 3]]
    assert isinstance(masks, aw.GraphSources) and masks.K == ds._reach_K
    x, lbl = ds.compute_flows_gpu(imgi, masks, lk, dev)
    assert lbl.shape == (4, 2 + 3 + 2, 64, 64) and torch.isfinite(lbl).all() and (lbl[:, 1] > 0).any()


# ----------------------------------------------------------------------------- one-pass spur removal (the support rule)
def _support_reference(A):
    """The support filter exactly as core.affinity._get_affinity_torch writes it (phases 4 and 6, one pass, no restoration):
    A (9, B, H, W) bool, connections between foreground pixels inside the frame. Returns the filtered graph."""
    from omnipose import utils
    steps = utils.kernel_setup(2)[0]; S = len(steps); D = 2; dims = (-2, -1); sup = utils.get_supporting_inds(steps)
    valid = utils.precompute_valid_mask(A.shape[-2:], steps, device=A.device); keep = A.sum(0) >= 3; out = A.clone()
    for i in range(S // 2):
        tuples = sup[i]; all_f, all_b = [], []
        for j in range(len(tuples)):
            f_inds = tuples[j]; b_inds = (S - 1 - np.array(tuples[-(j + 1)])).tolist()
            for f, b in zip(f_inds, b_inds): all_f.append(int(f)); all_b.append(int(b))
        neg = tuple(-int(steps[i][j]) for j in range(D)); fwd = tuple(int(steps[i][j]) for j in range(D))
        support = (A[all_f] & torch.roll(A[all_b], shifts=neg, dims=dims) & valid[all_f]).sum(0, dtype=torch.int32)
        c = A[i] & torch.roll(A[-(i + 1)], shifts=neg, dims=dims) & keep & torch.roll(keep, shifts=neg, dims=dims) & (support > 2)
        out[i] = torch.where(valid[i, 0], c, A[i]); out[-(i + 1)] = torch.where(valid[-(i + 1), 0], torch.roll(c, shifts=fwd, dims=dims), A[-(i + 1)])
    return out


def _warped_batch(interp, n=12, seed=0, shape=(80, 80), K=4):
    lab, links = _scene(); R = torch.from_numpy(aw.build_reach(lab, links, K=K)); rng = np.random.default_rng(seed); crops = []
    for _ in range(n):
        uy, ux = _coords(shape, rng.uniform(-6, 6), rng.uniform(-6, 6), rng.uniform(0.67, 1.5), rng.uniform(0, 2 * np.pi), lab.shape)
        if interp == "vote": crops.append(aw.vote_sources(R, uy, ux, K, "zeros"))
        else:
            yy, xx = torch.round(uy).long(), torch.round(ux).long(); inb = (yy >= 0) & (yy < lab.shape[0]) & (xx >= 0) & (xx < lab.shape[1])
            yc, xc = yy.clamp(0, lab.shape[0] - 1), xx.clamp(0, lab.shape[1] - 1); crops.append((R[:, yc, xc] * inb, yc.int(), xc.int()))
    return aw.warp_affinity(*(torch.stack([c[i] for c in crops]) for i in range(3)), K)


@pytest.mark.parametrize("interp", ["nearest", "vote"])
def test_support_spurs_is_the_mask_pipeline_rule(interp):
    aff, fg = _warped_batch(interp)
    A = aff & torch.stack([aw._at(fg, *aw.STEPS[k]) for k in range(9)]) & fg; A[aw.CENTER] = False
    ref = _support_reference(A)
    assert torch.equal(aw.support_spurs(aff, fg), fg & (ref.sum(0) < 2)) and aw.support_spurs(aff, fg).any()


@pytest.mark.parametrize("interp", ["nearest", "vote"])
def test_one_pass_leaves_no_spur_and_creates_none(interp):
    aff, fg = _warped_batch(interp, n=24, seed=3)
    a1, f1, gone = aw.remove_spurs(aff, fg)
    inside = torch.stack([aw._at(f1, *aw.STEPS[k]) for k in range(9)]) & f1; A = a1 & inside
    assert gone.any() and torch.equal(f1, fg & ~gone)
    assert not (f1 & (A[aw._CARDINAL].sum(0) < 2)).any()                    # no pixel with fewer than 2 face connections
    assert not (f1 & ~A[aw.NB].any(0)).any()                                # no loose pixel
    assert not aw.support_spurs(a1, f1).any()                               # a second pass finds nothing
    kept = f1.unsqueeze(0) & torch.stack([aw._at(f1, *aw.STEPS[k]) for k in range(9)])
    assert torch.equal(a1 & kept, aff & kept)                               # connections between surviving pixels are untouched


# ----------------------------------------------------------------------------- the block rule: no spur, by construction
def _warped_sources(interp, n=16, seed=7, shape=(80, 80), K=4):
    lab, links = _scene(); R = torch.from_numpy(aw.build_reach(lab, links, K=K)); rng = np.random.default_rng(seed); crops = []
    for _ in range(n):
        uy, ux = _coords(shape, rng.uniform(-6, 6), rng.uniform(-6, 6), rng.uniform(0.67, 1.5), rng.uniform(0, 2 * np.pi), lab.shape)
        if interp == "vote": crops.append(aw.vote_sources(R, uy, ux, K, "zeros"))
        else:
            yy, xx = torch.round(uy).long(), torch.round(ux).long(); inb = (yy >= 0) & (yy < lab.shape[0]) & (xx >= 0) & (xx < lab.shape[1])
            yc, xc = yy.clamp(0, lab.shape[0] - 1), xx.clamp(0, lab.shape[1] - 1); crops.append((R[:, yc, xc] * inb, yc.int(), xc.int()))
    return tuple(torch.stack([c[i] for c in crops]) for i in range(3))


@pytest.mark.parametrize("interp", ["nearest", "vote"])
def test_block_rule_guarantee(interp):
    """Every pixel of the result lies in a fully connected 2 x 2 block; so no spur by any of the tests; and a second
    application changes nothing."""
    K = 4; Rp, yp, xp = _warped_sources(interp); a0, f0 = aw.warp_affinity(Rp, yp, xp, K)
    assert (f0 & ~aw.in_solid_block(a0, f0)).any()                              # the raw warp does have spurs
    aff, fg, (n_del, n_join) = aw.block_rule(Rp, yp, xp, K, count=True)
    assert n_del > 0 and n_join > 0
    assert torch.equal(aw.in_solid_block(aff, fg), fg)                           # the guarantee
    inside = torch.stack([aw._at(fg, *aw.STEPS[k]) for k in range(9)]) & fg; A = aff & inside
    assert not (fg & (A[aw._CARDINAL].sum(0) < 2)).any() and not aw.support_spurs(aff, fg).any()
    a2, f2 = aw.warp_affinity(Rp, yp, xp, K); assert torch.equal(a2, aff) and torch.equal(f2, fg)      # the graph is the graph of the sources
    a3, f3, again = aw.block_rule(Rp.clone(), yp.clone(), xp.clone(), K, count=True)
    assert again == (0, 0) and torch.equal(a3, aff) and torch.equal(f3, fg)     # idempotent
    assert not (fg & ~f0).any()                                                 # never adds foreground


def test_block_rule_never_joins_objects_or_bridges_a_self_contact():
    lab, links = _scene(); K = 4; comp = torch.from_numpy(_components(lab, links)); Rp, yp, xp = _warped_sources("vote")
    aff, fg, _ = aw.block_rule(Rp, yp, xp, K); c = comp[yp.long(), xp.long()]; sy, sx = yp.long(), xp.long(); arm = (sx < 66) & (sx >= 20)
    for k in aw.NB:
        dy, dx = aw.STEPS[k]; inner = aw._at(torch.ones_like(fg), dy, dx); q = lambda t: torch.roll(t, (-dy, -dx), (1, 2))
        assert not (aff[k] & inner & (c != q(c))).any()
        across = (((sy <= 25) & (sy >= 20) & (q(sy) >= 26) & (q(sy) < 32)) | ((q(sy) <= 25) & (q(sy) >= 20) & (sy >= 26) & (sy < 32))) & arm & (q(sx) < 66) & (q(sx) >= 20)
        assert not (aff[k] & inner & across).any()


def test_block_rule_leaves_a_clean_graph_alone():
    """Blocks of pixels at least 2 wide, unwarped: nothing to do."""
    lab = np.zeros((40, 40), np.int32); lab[4:14, 4:30] = 1; lab[14:24, 4:30] = 2; lab[28:36, 10:12] = 3; K = 4
    R = torch.from_numpy(aw.build_reach(lab, None, K=K)); yy, xx = torch.meshgrid(torch.arange(40), torch.arange(40), indexing="ij")
    Rp, yp, xp = R[None].clone(), yy.int()[None].clone(), xx.int()[None].clone(); a0, f0 = aw.warp_affinity(Rp, yp, xp, K)
    aff, fg, n = aw.block_rule(Rp, yp, xp, K, count=True)
    assert n == (0, 0) and torch.equal(aff, a0) and torch.equal(fg, f0)


@pytest.mark.parametrize("K", [3, 4])
def test_forward_planes_hold_the_whole_graph(K):
    lab, links = _scene(); R = torch.from_numpy(aw.build_reach(lab, links, K=K)); rng = np.random.default_rng(2); crops = []
    for _ in range(8):
        uy, ux = _coords((60, 72), rng.uniform(-6, 6), rng.uniform(-6, 6), rng.uniform(0.5, 1.6), rng.uniform(0, 2 * np.pi), lab.shape)
        crops.append(aw.vote_sources(R, uy, ux, K, "zeros" if len(crops) % 2 else "reflection"))
    S = tuple(torch.stack([c[i] for c in crops]) for i in range(3))
    E, f = aw._forward_edges(*S, K); a = aw._assemble(E, f); ar, fr = aw.warp_affinity(*S, K)
    assert torch.equal(a, ar) and torch.equal(f, fr)


# ----------------------------------------------------------------------------- complete before erasing (the default cleanup)
def _thin_scene():
    """Diagonal filaments 2 to 3 px wide, a hairpin with touching arms (linked pieces), and a block."""
    lab = np.zeros((120, 120), np.int32); yy, xx = np.mgrid[:120, :120]
    for i, (w, off) in enumerate(((2.0, -40), (2.5, 0), (3.0, 40)), start=1):
        lab[(np.abs(yy - xx - off) < w / np.sqrt(2) * 1.0) & (yy > 5) & (yy < 115) & (xx > 5) & (xx < 115)] = i
    lab[90:96, 10:50] = 4; lab[96:102, 10:50] = 6; lab[90:102, 50:56] = 5
    return lab, {(4, 5), (5, 6)}


def _complete_batch(seed=0, n=10, K=4):
    lab, links = _thin_scene(); R = torch.from_numpy(aw.build_reach(lab, links, K=K)); rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        uy, ux = _coords((96, 96), rng.uniform(-4, 4), rng.uniform(-4, 4), rng.uniform(0.67, 1.4), rng.uniform(0, 2 * np.pi), lab.shape)
        Rp, yp, xp, cy, cx = aw._vote(R.reshape(R.shape[0], -1), *(torch.tensor(v).view(1, 1, 1) for v in (0, lab.shape[0], lab.shape[1])), uy[None], ux[None], ["zeros"], K, coords=True)
        out.append((Rp[0], yp[0], xp[0], cy[0], cx[0]))
    return lab, links, [torch.stack([o[i] for o in out]) for i in range(5)]


def test_complete_rule_keeps_boundaries_and_removes_spurs_and_bridges():
    lab, links, (Rp, yp, xp, uy, ux) = _complete_batch(); K = 4; comp = torch.from_numpy(_components(lab, links))
    a0, f0 = aw.warp_affinity(Rp, yp, xp, K); sp0, br0 = aw.spurs_and_bridges(a0, f0)
    aff, fg, (nj, ne, na, left) = aw.complete_rule(Rp, yp, xp, K, uy, ux, count=True)
    assert (sp0 | br0).sum() > 20 and na > 0 and ne > 0
    assert left <= 0.1 * int((sp0 | br0).sum())                                # nearly everything flagged is resolved in one pass
    c = comp[yp.long(), xp.long()]
    for k in aw.NB:                                                             # no connection between two objects (graph read from the sources)
        dy, dx = aw.STEPS[k]; inner = aw._at(torch.ones_like(fg), dy, dx)
        assert not (aff[k] & inner & (c != torch.roll(c, (-dy, -dx), (1, 2)))).any()
    a2, f2 = aw.warp_affinity(Rp, yp, xp, K); assert torch.equal(a2, aff) and torch.equal(f2, fg)


def test_complete_rule_keeps_thin_filaments_whole():
    """Every object that is one connected piece after the plain warp is still one piece afterward."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    lab, links, (Rp, yp, xp, uy, ux) = _complete_batch(seed=3); K = 4; comp = _components(lab, links)
    def pieces(aff, fg, i):
        A, Fg = aff[:, i].numpy(), fg[i].numpy(); H, W = Fg.shape; idx = np.arange(H * W).reshape(H, W); r, cc = [], []
        for k in aw.NB:
            dy, dx = aw.STEPS[k]; ys = slice(max(0, -dy), H - max(0, dy)); xs = slice(max(0, -dx), W - max(0, dx)); yd = slice(max(0, dy), H + min(0, dy)); xd = slice(max(0, dx), W + min(0, dx))
            m = A[k][ys, xs] & Fg[ys, xs] & Fg[yd, xd]; r.append(idx[ys, xs][m]); cc.append(idx[yd, xd][m])
        r = np.concatenate(r); cc = np.concatenate(cc); _, l = connected_components(coo_matrix((np.ones(len(r), bool), (r, cc)), shape=(H * W, H * W)), directed=False); return np.where(Fg, l.reshape(H, W) + 1, 0)
    a0, f0 = aw.warp_affinity(Rp, yp, xp, K); obj0 = comp[yp.numpy(), xp.numpy()]
    y0, x0 = yp.clone(), xp.clone()
    aff, fg, _ = aw.complete_rule(Rp, yp, xp, K, uy, ux); obj1 = comp[yp.numpy(), xp.numpy()]
    for i in range(Rp.shape[0]):
        p0, p1 = pieces(a0, f0, i), pieces(aff, fg, i)
        for o in np.unique(obj0[i][f0[i].numpy()]):
            n0 = len(np.unique(p0[(obj0[i] == o) & f0[i].numpy()])); before = (obj1[i] == o) & fg[i].numpy()
            if n0 == 1 and before.sum() > 20:
                assert len(np.unique(p1[before])) == 1


def test_both_augmentation_paths_hand_over_sampling_points():
    lab, links = _scene(); K = 4; reach = aw.build_reach(lab, links, K=K); img = (lab > 0).astype(np.float32)[None] + 0.1
    for device in (None, torch.device("cpu")):
        np.random.seed(2); torch.manual_seed(2)
        res = aug.random_rotate_and_resize([img] * 3, [lab] * 3, scale_range=1.5, tyx=(64, 64), nchan=1, device=device, reach=[reach] * 3, reach_K=K, reach_interp="vote")
        src = res[1]; assert isinstance(src, aw.GraphSources) and src.uy is not None and tuple(src.uy.shape) == (3, 64, 64)
        s = src.to(torch.device("cpu")); r = aw.graph_to_flows_batch(s, torch.device("cpu"))
        assert torch.isfinite(r.T).all() and (r.labels > 0).any()


@pytest.mark.parametrize("coords", [True, False])
def test_dense_cleanup_equals_the_listed_one(coords):
    """complete_rule_dense (fixed shapes, what NVIDIA GPUs run and CUDA graphs capture) == complete_rule, bit for bit."""
    devs = ["cpu"] + (["cuda"] if torch.cuda.is_available() else []) + (["mps"] if torch.backends.mps.is_available() else [])
    for K, seed in ((4, 0), (4, 3), (3, 5), (5, 7)):
        _, _, S = _complete_batch(seed=seed, n=16, K=K); rng = np.random.default_rng(seed)
        noise = torch.from_numpy(rng.random(S[1].shape) < 0.04); S[0] = S[0] * ~noise.unsqueeze(1)     # holes, so that every stage is busy
        ref = [t.clone() for t in S]; c = ref[3:] if coords else [None, None]
        a, f, n = aw.complete_rule(*ref[:3], K, *c, count=True)
        assert min(n[:3]) > 0
        for dev in devs:
            got = [t.clone().to(dev) for t in S]; c = got[3:] if coords else [None, None]
            ad, fd = aw.complete_rule_dense(*got[:3], K, *c, size=S[1].numel())
            assert torch.equal(fd.cpu(), f) and torch.equal(ad.cpu(), a)
            assert all(torch.equal(u.cpu(), v) for u, v in zip(got[:3], ref[:3]))


def test_pixels_competing_for_one_neighbor():
    """_copy_listed: when several selected pixels choose the same pixel, the last one in reading order wins, on every device; an entry
    that is not selected changes nothing, even if it lists a contested pixel. (M1 GPUs have no 64-bit atomics.)"""
    H, W = 5, 6
    base = torch.arange(2 * H * W).view(2, H, W)
    #  four pixels around (2, 2) of crop 1 want it; (3, 3) wants it too but is not selected; crop 0 has one uncontested copy
    b, y, x = torch.tensor([1, 1, 1, 1, 1, 0]), torch.tensor([2, 1, 3, 2, 3, 0]), torch.tensor([3, 2, 2, 1, 3, 0])
    my, mx = torch.tensor([2, 2, 2, 2, 2, 0]), torch.tensor([2, 2, 2, 2, 2, 1])
    sel = torch.tensor([True, True, True, True, False, True])
    for dev in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []) + (["mps"] if torch.backends.mps.is_available() else []):
        Rp = torch.stack([base * 2 ** 40, base + 7], 1).to(dev)
        yp, xp = base.int().to(dev), (base + 1000).int().to(dev)
        want = Rp.clone(), yp.clone(), xp.clone()
        for t in want:
            t[1, ..., 2, 2], t[0, ..., 0, 1] = t[1, ..., 3, 2].clone(), t[0, ..., 0, 0].clone()
        aw._copy_listed(Rp, yp, xp, *(t.to(dev) for t in (b, y, x, my, mx, sel)))
        assert all(torch.equal(u, v) for u, v in zip((Rp, yp, xp), want)), dev
