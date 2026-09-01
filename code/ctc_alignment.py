"""Shared CTC decoding and A-site window construction."""

import fast_ctc_decode
import numpy as np


CTC_MOVE_MODE = "ctc"
VITERBI_MOVE_MODE = "viterbi"
MOVE_MODES = (CTC_MOVE_MODE, VITERBI_MOVE_MODE)


def decode_actg_with_retry(
    probabilities,
    alphabet,
    beam_size=10,
    max_beam_size=30,
):
    sequence, moves = fast_ctc_decode.beam_search(
        probabilities,
        alphabet,
        beam_size=beam_size,
    )
    if sequence:
        return sequence, moves

    for retry_beam_size in range(beam_size + 5, max_beam_size + 1, 5):
        sequence, moves = fast_ctc_decode.beam_search(
            probabilities,
            alphabet,
            beam_size=retry_beam_size,
        )
        if sequence:
            return sequence, moves
    return "", []


def build_ctc_move_a_windows(sequence, moves, frame_count):
    """Build left-closed, right-open A-site windows from beam-search moves."""
    frame_count = int(frame_count)
    windows = [None] * len(sequence)
    for base_index, base in enumerate(sequence):
        if base != "A" or base_index >= len(moves):
            continue

        left_boundary = int(moves[base_index])
        right_boundary = (
            int(moves[base_index + 1])
            if base_index + 1 < len(moves)
            else frame_count
        )
        start_frame = left_boundary
        end_frame = min(right_boundary, frame_count)
        if start_frame < end_frame:
            windows[base_index] = (start_frame, end_frame)
    return windows


def _forced_viterbi_path(probabilities, sequence, alphabet):
    if not sequence:
        return None, None

    blank = alphabet[0]
    symbol_to_index = {symbol: index for index, symbol in enumerate(alphabet)}
    extended_sequence = [blank]
    for base in sequence:
        if base not in symbol_to_index:
            return None, None
        extended_sequence.extend([base, blank])

    emission_indices = np.asarray(
        [symbol_to_index[symbol] for symbol in extended_sequence],
        dtype=np.int64,
    )
    emission_probabilities = np.asarray(probabilities, dtype=np.float64)[
        :, emission_indices
    ]
    frame_count, state_count = emission_probabilities.shape
    if frame_count <= 0 or state_count <= 0:
        return None, None

    negative_infinity = -1e30
    log_probabilities = np.log(emission_probabilities + 1e-10)

    can_skip = np.zeros(state_count, dtype=bool)
    for state in range(3, state_count, 2):
        can_skip[state] = (
            extended_sequence[state] != blank
            and extended_sequence[state] != extended_sequence[state - 2]
        )

    previous_scores = np.full(state_count, negative_infinity, dtype=np.float64)
    current_scores = np.full(state_count, negative_infinity, dtype=np.float64)
    best_scores = np.full(state_count, negative_infinity, dtype=np.float64)
    choices = np.zeros(state_count, dtype=np.int64)
    backpointers = np.full(
        (frame_count, state_count),
        -1,
        dtype=np.int64,
    )
    previous_scores[0] = log_probabilities[0, 0]
    if state_count > 1:
        previous_scores[1] = log_probabilities[0, 1]

    state_indices = np.arange(state_count, dtype=np.int64)
    for frame in range(1, frame_count):
        best_scores[:] = previous_scores
        choices.fill(0)

        advance_one_scores = previous_scores[:-1]
        better = advance_one_scores > best_scores[1:]
        if np.any(better):
            best_scores[1:][better] = advance_one_scores[better]
            choices[1:][better] = 1

        advance_two_scores = previous_scores[:-2]
        advance_two_valid = can_skip[2:]
        better = advance_two_valid & (advance_two_scores > best_scores[2:])
        if np.any(better):
            best_scores[2:][better] = advance_two_scores[better]
            choices[2:][better] = 2

        current_scores[:] = log_probabilities[frame] + best_scores
        backpointers[frame] = state_indices - choices

        reachable_state_count = min(state_count, 2 * (frame + 1))
        current_scores[reachable_state_count:] = negative_infinity
        backpointers[frame, reachable_state_count:] = -1
        previous_scores, current_scores = current_scores, previous_scores

    if state_count == 1:
        return np.zeros(frame_count, dtype=np.int64), extended_sequence

    last_state = (
        state_count - 1
        if previous_scores[state_count - 1] > previous_scores[state_count - 2]
        else state_count - 2
    )
    if previous_scores[last_state] <= negative_infinity / 2:
        return None, None

    path = np.full(frame_count, -1, dtype=np.int64)
    path[-1] = last_state
    for frame in range(frame_count - 2, -1, -1):
        previous_state = backpointers[frame + 1, path[frame + 1]]
        if previous_state < 0:
            return None, None
        path[frame] = previous_state
    return path, extended_sequence


def _state_time_spans(path, state_count):
    starts = np.full(state_count, -1, dtype=np.int64)
    ends = np.zeros(state_count, dtype=np.int64)
    lengths = np.zeros(state_count, dtype=np.int64)

    for frame, state_value in enumerate(path):
        state = int(state_value)
        if 0 <= state < state_count:
            if starts[state] < 0:
                starts[state] = frame
            ends[state] = frame + 1

    seen = starts >= 0
    lengths[seen] = ends[seen] - starts[seen]
    starts[~seen] = 0
    return starts, ends, lengths


def build_viterbi_a_windows(
    probabilities,
    sequence,
    alphabet,
    frame_count,
    left_extend=0,
):
    """Build guarded A-site windows from a fixed-sequence CTC Viterbi path."""
    path, extended_sequence = _forced_viterbi_path(
        probabilities,
        sequence,
        alphabet,
    )
    if path is None or extended_sequence is None:
        return None

    frame_count = int(frame_count)
    left_extend = max(0, int(left_extend))
    state_starts, state_ends, state_lengths = _state_time_spans(
        path,
        len(extended_sequence),
    )
    windows = [None] * len(sequence)

    for base_index, base in enumerate(sequence):
        if base != "A":
            continue

        base_state = 2 * base_index + 1
        downstream_blank_state = base_state + 1
        previous_base_state = base_state - 2
        next_base_state = base_state + 2

        if (
            base_state >= len(extended_sequence)
            or state_lengths[base_state] <= 0
        ):
            continue

        base_start = int(state_starts[base_state])
        base_end = int(state_ends[base_state])
        blank_length = (
            int(state_lengths[downstream_blank_state])
            if downstream_blank_state < len(extended_sequence)
            else 0
        )
        padding = max(1, int(np.ceil(blank_length / 2.0)))

        if previous_base_state >= 1 and state_lengths[previous_base_state] > 0:
            left_guard = int(state_ends[previous_base_state])
        else:
            left_guard = 0

        if (
            next_base_state < len(extended_sequence)
            and state_lengths[next_base_state] > 0
        ):
            right_guard = int(state_starts[next_base_state]) + 1
        else:
            right_guard = frame_count

        start_frame = max(0, base_start - padding, left_guard)
        end_frame = min(frame_count, base_end + padding, right_guard)

        if end_frame <= start_frame:
            start_frame = max(0, min(base_start, frame_count - 1))
            end_frame = min(frame_count, max(base_end, start_frame + 1))

        if left_extend > 0:
            start_frame = max(0, start_frame - left_extend)

        if start_frame < end_frame:
            windows[base_index] = (start_frame, end_frame)
    return windows


def decode_actg_and_windows(
    probabilities,
    alphabet,
    beam_size=10,
    max_beam_size=30,
    move_mode=CTC_MOVE_MODE,
    a_window_left_extend=2,
):
    sequence, moves = decode_actg_with_retry(
        probabilities,
        alphabet=alphabet,
        beam_size=beam_size,
        max_beam_size=max_beam_size,
    )
    if not sequence:
        return "", None

    if move_mode == CTC_MOVE_MODE:
        windows = build_ctc_move_a_windows(
            sequence,
            moves,
            frame_count=probabilities.shape[0],
        )
    elif move_mode == VITERBI_MOVE_MODE:
        windows = build_viterbi_a_windows(
            probabilities,
            sequence,
            alphabet,
            frame_count=probabilities.shape[0],
            left_extend=a_window_left_extend,
        )
    else:
        raise ValueError(
            f"Unsupported move mode {move_mode!r}; expected one of {MOVE_MODES}."
        )
    return sequence, windows
