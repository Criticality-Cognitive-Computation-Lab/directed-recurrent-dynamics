import torch
import numpy as np

def generate_input(phase_ends, patterns, device=None):
    """
    Concatenate temporal phases into a full input tensor.
    Input: [steps, n_neurons]
    """
    assert len(phase_ends) == len(patterns)
    if len(phase_ends) == 0:
        return torch.empty((0, patterns[0].numel()), device=device) 
    # Pre-allocate total size
    total_steps = phase_ends[-1]
    num_neurons = patterns[0].numel()
    Inp = torch.empty((total_steps, num_neurons), device=device)
    start = 0
    for pattern, end in zip(patterns, phase_ends):
        Inp[start:end] = pattern
        start = end   
    return Inp

def make_patch(grid_size, center, radius, amplitude=0.5, device=None):
    """
    Generate a circular patch on a flattened grid with Periodic Boundary Conditions (PBC).
    """
    xs = torch.arange(grid_size, device=device).view(-1, 1)
    ys = torch.arange(grid_size, device=device).view(1, -1)
    dx = torch.abs(xs - center[0])
    dx = torch.minimum(dx, grid_size - dx)
    dy = torch.abs(ys - center[1])
    dy = torch.minimum(dy, grid_size - dy)
    dist2 = dx**2 + dy**2
    mask = (dist2 <= radius**2).float()
    return mask.flatten() * amplitude

def make_moving_tracks(args, phase_duration=25, radius=6, amp=15.0, 
                       bounds=[0.1, 0.9], speed=0.1):
    assert phase_duration * speed >= 1.0, "Phase duration too short; waste of memory."
    if isinstance(args, dict):
        grid = args['grid_size']
        device = args['device']
    else:
        grid = args.grid_size
        device = args.device
    
    start_pos = bounds[0] * grid
    end_pos = bounds[1] * grid
    total_distance = end_pos - start_pos
    total_time = total_distance / speed if speed > 0 else float('inf')
    n_positions = int(total_time // phase_duration)
    
    print(f"Total distance: {total_distance:.1f} pixels", flush=True)
    print(f"Speed: {speed} pixels/step", flush=True)
    print(f"Total time: {total_time:.1f} steps", flush=True)
    print(f"Using {n_positions} patterns (phase: {phase_duration} step each)", flush=True)
    
    positions = []
    for i in range(n_positions):
        t = i * phase_duration
        displacement = speed * t
        displacement = min(displacement, total_distance)
        pos = start_pos + displacement
        positions.append(pos)
    
    patterns = []
    phase_ends = []
    for i, pos in enumerate(positions):
        patch = make_patch(grid, (int(pos), int(pos)), radius, amp, device)
        patterns.append(patch)
        phase_ends.append((i + 1) * phase_duration)
    
    I_ex = generate_input(phase_ends, patterns, device)
    return I_ex, patterns, phase_ends

def make_falling_tracks(args, phase_duration=50, radius=6, amp=15.0, bounds=[0.1, 0.9],
                        gravity_acc=0.0001, initial_speed=0.0):
    """Free fall trajectory: s = v₀·t + ½·a·t²"""
    if isinstance(args, dict):
        grid = args['grid_size']
        device = args['device']
    else:
        grid = args.grid_size
        device = args.device
    
    start_pos = bounds[0] * grid
    end_pos = bounds[1] * grid
    total_distance = end_pos - start_pos
    
    a_coeff = 0.5 * gravity_acc
    b_coeff = initial_speed
    c_coeff = -total_distance
    discriminant = b_coeff**2 - 4 * a_coeff * c_coeff
    
    if discriminant < 0:
        max_time = float('inf')
        max_patterns = 15
    else:
        max_time = (-b_coeff + np.sqrt(discriminant)) / (2 * a_coeff)
        max_patterns = int(max_time // phase_duration)
    
    n_positions = max_patterns
    print(f"Total distance: {total_distance:.1f} pixels", flush=True)
    print(f"Maximum time to boundary: {max_time:.1f} steps", flush=True)
    print(f"Using {n_positions} patterns (phase: {phase_duration} steps each)", flush=True)
    
    patterns = []
    phase_ends = []
    
    for i in range(n_positions):
        t = i * phase_duration
        displacement = initial_speed * t + 0.5 * gravity_acc * (t ** 2)
        displacement = min(displacement, total_distance)
        pos = start_pos + displacement
        
        patch = make_patch(grid, (int(pos), int(pos)), radius, amp, device)
        patterns.append(patch)
        phase_ends.append((i + 1) * phase_duration)
    
    I_ex = generate_input(phase_ends, patterns, device)
    return I_ex, patterns, phase_ends

def make_skipped_tracks(args, phase_duration=25, radius=6, amp=15.0, bounds=[0.1, 0.9],
                        speed=0.1, gravity_acc=0.0001, initial_speed=0.0, mode='moving'):
    if mode == 'moving':
        I_ex_full, patterns_full, phase_ends = make_moving_tracks(
            args, phase_duration, radius, amp, bounds, speed
        )
    elif mode == 'falling':
        I_ex_full, patterns_full, phase_ends = make_falling_tracks(
            args, phase_duration, radius, amp, bounds, gravity_acc, initial_speed
        )
    
    if isinstance(args, dict):
        grid = args['grid_size']
        device = args['device']
    else:
        grid = args.grid_size
        device = args.device
    
    patterns_skipped = []
    n_positions = len(patterns_full)
    
    for i in range(n_positions):
        if i % 2 == 0:
            patterns_skipped.append(patterns_full[i])
        else:
            patterns_skipped.append(torch.zeros(grid * grid, device=device))
    I_ex_skipped = generate_input(phase_ends, patterns_skipped, device)
    print(f"Skipped tracks: {n_positions} total positions, {n_positions//2 + n_positions%2} active patterns", flush=True)
    
    return I_ex_skipped, patterns_skipped, phase_ends

def make_early_tracks(args, phase_duration=25, radius=6, amp=15.0, bounds=[0.1, 0.9],
                        speed=0.1, gravity_acc=0.0001, initial_speed=0.0, mode='moving'):
    if mode == 'moving':
        I_ex_full, patterns_full, phase_ends = make_moving_tracks(
            args, phase_duration, radius, amp, bounds, speed
        )
    elif mode == 'falling':
        I_ex_full, patterns_full, phase_ends = make_falling_tracks(
            args, phase_duration, radius, amp, bounds, gravity_acc, initial_speed
        )
    
    if isinstance(args, dict):
        grid = args['grid_size']
        device = args['device']
    else:
        grid = args.grid_size
        device = args.device
    
    patterns_skipped = []
    n_positions = len(patterns_full)
    
    for i in range(n_positions):
        if i <= int(n_positions*0.7):
            patterns_skipped.append(patterns_full[i])
        else:
            patterns_skipped.append(torch.zeros(grid * grid, device=device))
    I_ex_skipped = generate_input(phase_ends, patterns_skipped, device)
    print(f"Presented {n_positions*0.7} patterns, hopefully we'll see the network push it..", flush=True)
    
    return I_ex_skipped, patterns_skipped, phase_ends

def make_reversed_tracks(args, phase_duration=25, radius=6, amp=15.0, 
                        bounds=[0.1, 0.9], speed=0.1):
    I_ex_full, patterns_full, phase_ends = make_moving_tracks(
        args, phase_duration, radius, amp, bounds, speed
    )
    patterns_reversed = patterns_full[::-1]
    I_ex_reversed = generate_input(phase_ends, patterns_reversed, 
                                   device=patterns_full[0].device)
    
    print(f"[Reversed Tracks] Playing trajectory backwards: {len(patterns_reversed)} positions", flush=True)
    return I_ex_reversed, patterns_reversed, phase_ends

def make_orthogonal_tracks(args, phase_duration=25, radius=6, amp=15.0, 
                          bounds=[0.1, 0.9], speed=0.1):
    if isinstance(args, dict):
        grid = args['grid_size']
        device = args['device']
    else:
        grid = args.grid_size
        device = args.device
    
    start_pos = bounds[0] * grid
    end_pos = bounds[1] * grid
    total_distance = end_pos - start_pos
    total_time = total_distance / speed if speed > 0 else float('inf')
    n_positions = int(total_time // phase_duration)
    
    print(f"[Orthogonal Tracks] Creating orthogonal trajectory", flush=True)
    print(f"Total distance: {total_distance:.1f} pixels, {n_positions} positions", flush=True)
    
    patterns = []
    phase_ends = []
    
    for i in range(n_positions):
        t = i * phase_duration
        displacement = speed * t
        displacement = min(displacement, total_distance)
        x_pos = end_pos - displacement
        y_pos = start_pos + displacement
        
        patch = make_patch(grid, (int(x_pos), int(y_pos)), radius, amp, device)
        patterns.append(patch)
        phase_ends.append((i + 1) * phase_duration)
    
    I_ex = generate_input(phase_ends, patterns, device)
    return I_ex, patterns, phase_ends

def make_turn90_tracks(args, phase_duration=25, radius=6, amp=15.0, 
                      bounds=[0.1, 0.9], speed=0.1):
    if isinstance(args, dict):
        grid = args['grid_size']
        device = args['device']
    else:
        grid = args.grid_size
        device = args.device
    
    start_pos = bounds[0] * grid
    end_pos = bounds[1] * grid
    total_distance = end_pos - start_pos
    total_time = total_distance / speed if speed > 0 else float('inf')
    n_positions = int(total_time // phase_duration)
    
    mid_point = n_positions // 2
    patterns = []
    phase_ends = []
    
    for i in range(mid_point):
        t = i * phase_duration
        displacement = speed * t
        pos = start_pos + displacement
        
        patch = make_patch(grid, (int(pos), int(pos)), radius, amp, device)
        patterns.append(patch)
        phase_ends.append((i + 1) * phase_duration)
    
    mid_x = start_pos + speed * mid_point * phase_duration
    mid_y = mid_x
    
    for i in range(mid_point, n_positions):
        t = (i - mid_point) * phase_duration
        displacement = speed * t
        x_pos = min(mid_x + displacement, end_pos)
        y_pos = max(mid_y - displacement, bounds[0] * grid)
        patch = make_patch(grid, (int(x_pos), int(y_pos)), radius, amp, device)
        patterns.append(patch)
        phase_ends.append((i + 1) * phase_duration)
    
    I_ex = generate_input(phase_ends, patterns, device)
    return I_ex, patterns, phase_ends

def make_abrupt_stop_tracks(args, phase_duration=25, radius=6, amp=15.0, 
                           bounds=[0.1, 0.9], speed=0.1, stop_fraction=0.5):
    I_ex_full, patterns_full, phase_ends = make_moving_tracks(
        args, phase_duration, radius, amp, bounds, speed
    )
    
    if isinstance(args, dict):
        device = args['device']
    else:
        device = args.device
    
    n_positions = len(patterns_full)
    stop_point = int(n_positions * stop_fraction)
    
    print(f"[Abrupt Stop Tracks] Moving for {stop_point} steps, then stopping abruptly", flush=True)
    print(f"Total positions: {n_positions}, stop at: {stop_point} ({stop_fraction*100:.0f}%)", flush=True)
    
    patterns_stopped = []
    for i in range(stop_point):
        patterns_stopped.append(patterns_full[i])
    
    stop_pattern = patterns_full[stop_point - 1]
    for i in range(stop_point, n_positions):
        patterns_stopped.append(stop_pattern)
    
    I_ex_stopped = generate_input(phase_ends, patterns_stopped, device)
    return I_ex_stopped, patterns_stopped, phase_ends


def make_parallel_diagonal_tracks(args, phase_duration=25, radius=6, amp=15.0,
                                  bounds=[0.1, 0.9], speed=0.1, perp_offset=0.0):
    """
    Generate a trajectory parallel to the main diagonal with a perpendicular offset.
    The main diagonal goes from (start, start) to (end, end) along (1, 1).
    Positive offsets shift toward (-x, +y) and negative offsets toward (+x, -y).
    """
    if isinstance(args, dict):
        grid = args['grid_size']
        device = args['device']
    else:
        grid = args.grid_size
        device = args.device

    start_pos = bounds[0] * grid
    end_pos = bounds[1] * grid
    total_distance = end_pos - start_pos
    total_time = total_distance / speed if speed > 0 else float('inf')
    n_positions = int(total_time // phase_duration)

    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    dx = -perp_offset * inv_sqrt2
    dy =  perp_offset * inv_sqrt2

    print(f"[Parallel Tracks] offset={perp_offset:.1f}px, "
          f"dx={dx:.1f}, dy={dy:.1f}, {n_positions} positions", flush=True)

    patterns = []
    phase_ends_list = []
    for i in range(n_positions):
        t = i * phase_duration
        displacement = min(speed * t, total_distance)
        base_pos = start_pos + displacement
        cx = (base_pos + dx) % grid
        cy = (base_pos + dy) % grid
        patch = make_patch(grid, (cx, cy), radius, amp, device)
        patterns.append(patch)
        phase_ends_list.append((i + 1) * phase_duration)
        
    I_ex = generate_input(phase_ends_list, patterns, device)
    return I_ex, patterns, phase_ends_list


def make_occluded_tracks(args, phase_duration=20, radius=6, amp=20.0,
                         bounds=[0.1, 0.9], speed=0.15, occlude_segment=3):
    _, patterns_full, phase_ends = make_moving_tracks(
        args, phase_duration, radius, amp, bounds, speed
    )

    if isinstance(args, dict):
        grid = args['grid_size']
        device = args['device']
    else:
        grid = args.grid_size
        device = args.device

    n_positions = len(patterns_full)
    if n_positions == 0:
        raise ValueError("No trajectory positions were generated. Check phase_duration, bounds, and speed.")
    if not (1 <= occlude_segment <= 5):
        raise ValueError(f"occlude_segment must be in [1, 5], got {occlude_segment}.")

    seg_idx = occlude_segment - 1
    seg_size = n_positions / 5.0
    zero_pattern = torch.zeros(grid * grid, device=device)

    patterns_occluded = []
    for i, pattern in enumerate(patterns_full):
        current_seg = int(i / seg_size)
        if current_seg >= 5:
            current_seg = 4

        if current_seg == seg_idx:
            patterns_occluded.append(zero_pattern.clone())
        else:
            patterns_occluded.append(pattern)

    I_ex_occluded = generate_input(phase_ends, patterns_occluded, device)

    print(
        f"[Occluded Tracks] Segment {occlude_segment}/5 removed. "
        f"Cycle length: {phase_ends[-1]} steps. "
        f"Positions: {n_positions}. No spontaneous segment prepended.",
        flush=True,
    )

    return I_ex_occluded, patterns_occluded, phase_ends

def make_prefix_occluded_tracks(args, phase_duration=20, radius=6, amp=20.0,
                                bounds=[0.1, 0.9], speed=0.15,
                                visible_prefix_segments=1, n_segments=5):
    """
    Clean prefix-occlusion trajectory.

    The diagonal trajectory is divided into n_segments equal temporal segments.
    Segments 1..visible_prefix_segments contain the moving visual input.
    All later segments are zero-input/hidden.

    Examples with n_segments=5:
        visible_prefix_segments=1 -> seg1 visible, seg2-5 hidden
        visible_prefix_segments=2 -> seg1-2 visible, seg3-5 hidden
        visible_prefix_segments=3 -> seg1-3 visible, seg4-5 hidden
        visible_prefix_segments=4 -> seg1-4 visible, seg5 hidden

    No spontaneous segment is prepended. One input cycle is one physical trajectory.
    """
    _, patterns_full, phase_ends = make_moving_tracks(
        args, phase_duration, radius, amp, bounds, speed
    )

    if isinstance(args, dict):
        grid = args['grid_size']
        device = args['device']
    else:
        grid = args.grid_size
        device = args.device

    n_positions = len(patterns_full)
    if n_positions == 0:
        raise ValueError("No trajectory positions were generated. Check phase_duration, bounds, and speed.")
    if not (0 <= int(visible_prefix_segments) <= int(n_segments)):
        raise ValueError(
            f"visible_prefix_segments must be in [0, {n_segments}], got {visible_prefix_segments}."
        )

    visible_prefix_segments = int(visible_prefix_segments)
    n_segments = int(n_segments)
    seg_size = n_positions / float(n_segments)
    zero_pattern = torch.zeros(grid * grid, device=device)

    patterns_prefix = []
    visible_counts = [0 for _ in range(n_segments)]
    hidden_counts = [0 for _ in range(n_segments)]

    for i, pattern in enumerate(patterns_full):
        seg0 = int(i / seg_size)
        if seg0 >= n_segments:
            seg0 = n_segments - 1
        seg1 = seg0 + 1

        if seg1 <= visible_prefix_segments:
            patterns_prefix.append(pattern)
            visible_counts[seg0] += 1
        else:
            patterns_prefix.append(zero_pattern.clone())
            hidden_counts[seg0] += 1

    I_ex_prefix = generate_input(phase_ends, patterns_prefix, device)

    print(
        f"[Prefix Occluded Tracks] visible segments=1..{visible_prefix_segments}/{n_segments}; "
        f"hidden segments={visible_prefix_segments + 1}..{n_segments}. "
        f"Cycle length: {phase_ends[-1]} steps. Positions: {n_positions}. "
        f"Visible counts={visible_counts}; Hidden counts={hidden_counts}. "
        f"No spontaneous segment prepended.",
        flush=True,
    )

    return I_ex_prefix, patterns_prefix, phase_ends


def make_moving_track_population_indices(
    grid_size,
    phase_duration=25,
    radius=6,
    bounds=(0.1, 0.9),
    speed=0.1,
    excitatory_only=True,
    validate_against_make_patch=True,
):
    """Fast population-index counterpart of ``make_moving_tracks``.

    It uses the same integer centers and periodic circular-patch rule, but returns only
    active neuron indices instead of allocating the dense [time, neuron] input tensor.
    This is intended for post-hoc structural analyses.
    """
    import numpy as _np

    if phase_duration * speed < 1.0:
        raise ValueError("phase_duration * speed must be at least one lattice unit")
    start_pos = float(bounds[0]) * int(grid_size)
    end_pos = float(bounds[1]) * int(grid_size)
    total_distance = end_pos - start_pos
    total_time = total_distance / float(speed) if speed > 0 else float("inf")
    n_positions = int(total_time // int(phase_duration))
    if n_positions <= 0:
        raise ValueError("Trajectory parameters produced no positions")

    rows = _np.arange(grid_size, dtype=_np.int32)[:, None]
    cols = _np.arange(grid_size, dtype=_np.int32)[None, :]
    groups = []
    centers = []
    phase_ends = []
    for m in range(n_positions):
        displacement = min(float(speed) * int(phase_duration) * m, total_distance)
        position = int(start_pos + displacement)
        drow = _np.abs(rows - position)
        drow = _np.minimum(drow, grid_size - drow)
        dcol = _np.abs(cols - position)
        dcol = _np.minimum(dcol, grid_size - dcol)
        active = (drow * drow + dcol * dcol) <= float(radius) ** 2
        if excitatory_only:
            inhibitory = ((rows % 2) == 1) & ((cols % 2) == 1)
            active = active & (~inhibitory)
        groups.append(_np.flatnonzero(active.ravel()).astype(_np.int32))
        centers.append((position, position))
        phase_ends.append((m + 1) * int(phase_duration))

    if validate_against_make_patch:
        # Validate representative positions against the original torch implementation.
        for m in sorted({0, n_positions // 2, n_positions - 1}):
            position = centers[m][0]
            patch = make_patch(grid_size, (position, position), radius, amplitude=1.0, device="cpu")
            expected = patch.detach().cpu().numpy().reshape(grid_size, grid_size) > 0
            if excitatory_only:
                expected = expected & (~(((rows % 2) == 1) & ((cols % 2) == 1)))
            expected_idx = _np.flatnonzero(expected.ravel()).astype(_np.int32)
            if not _np.array_equal(expected_idx, groups[m]):
                raise RuntimeError(f"Fast input_gen population reconstruction failed validation at position {m}")

    return groups, _np.asarray(centers, dtype=_np.int16), _np.asarray(phase_ends, dtype=_np.int32)
