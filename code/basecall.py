"""Basecall POD5 or FAST5 reads with Viterbi A-site windows."""

import argparse
import concurrent.futures
import logging
import os
import random
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from ctc_alignment import (
    CTC_MOVE_MODE,
    VITERBI_MOVE_MODE,
    decode_actg_and_windows,
)
from model import BasecallingModel

try:
    import h5py
except ImportError:  # POD5-only use does not require h5py.
    h5py = None

try:
    import vbz_h5py_plugin  # noqa: F401
except ImportError:  # Uncompressed FAST5 input does not require the VBZ plugin.
    vbz_h5py_plugin = None

try:
    from pod5 import Reader as Pod5Reader
except ImportError:  # FAST5-only use does not require pod5.
    Pod5Reader = None


CODE_ROOT = Path(__file__).resolve().parent.parent
RNA_PRESETS = {
    "RNA002": {
        "model": CODE_ROOT / "model" / "RNA_002.tar",
        "modidec_model": CODE_ROOT / "test" / "ModiDec_002" / "RNA002.tar",
        "modidec_input": CODE_ROOT / "test" / "ModiDec_002" / "data",
        "default_use_amp": True,
    },
    "RNA004": {
        "model": CODE_ROOT / "model" / "RNA_004.tar",
        "modidec_model": CODE_ROOT / "test" / "ModiDec_004" / "RNA004.pth.tar",
        "modidec_input": CODE_ROOT / "test" / "ModiDec_004" / "data",
        "default_use_amp": False,
    },
}


def parse_rna_type(value):
    normalized = value.strip().upper().replace("_", "").replace("-", "")
    if normalized in {"002", "RNA002"}:
        return "RNA002"
    if normalized in {"004", "RNA004"}:
        return "RNA004"
    raise argparse.ArgumentTypeError(
        f"Unsupported RNA type {value!r}; expected RNA002 or RNA004."
    )


def resolve_prediction_paths(args):
    preset = RNA_PRESETS[args.rna]

    if args.input is not None:
        input_path = Path(args.input).expanduser()
    elif args.modidec:
        input_path = preset["modidec_input"]
    else:
        raise ValueError("`--input` is required unless `--modidec` is used.")

    if args.model_path is not None:
        model_path = Path(args.model_path).expanduser()
    elif args.modidec:
        model_path = preset["modidec_model"]
    else:
        model_path = preset["model"]

    input_path = input_path.resolve()
    model_path = model_path.resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Model checkpoint does not exist: {model_path}")

    args.input = str(input_path)
    args.model_path = str(model_path)
    if args.use_amp is None:
        args.use_amp = preset["default_use_amp"]
    return args


def set_global_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def med_mad(x, factor=1.4826):
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * factor
    return med, mad


def segment(signal, seq_len):
    pad = (-len(signal)) % seq_len
    if pad > 0:
        signal = np.concatenate((signal, np.zeros(pad, dtype=signal.dtype)))
    nrows = ((signal.size - seq_len) // seq_len) + 1
    stride = signal.strides[0]
    return np.lib.stride_tricks.as_strided(
        signal,
        shape=(nrows, seq_len),
        strides=(seq_len * stride, stride),
    )


def resolve_device(use_gpu):
    if use_gpu:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is required by default but is not available to this process. "
                "Run on a GPU node with a visible NVIDIA GPU, or pass --cpu "
                "to explicitly use the CPU."
            )
        return torch.device("cuda")
    return torch.device("cpu")


def load_model(args):
    if args.model_path is None:
        raise ValueError("`--model_path` is required.")

    device = resolve_device(args.use_gpu)

    base_alphabet_size = len(args.alphabet) - 1
    model = BasecallingModel(final_layer_dim=base_alphabet_size, m_head_dim=2)
    checkpoint = torch.load(args.model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    model.to(device)
    return model, device


def get_input_files(input_path):
    """Return sorted POD5/FAST5 inputs from one file or a recursive directory."""
    supported_extensions = {".pod5", ".fast5"}
    if os.path.isfile(input_path):
        extension = os.path.splitext(input_path)[1].lower()
        if extension not in supported_extensions:
            raise ValueError(f"Input file is not POD5 or FAST5: {input_path}")
        return [input_path]
    if not os.path.isdir(input_path):
        raise ValueError(f"Input path does not exist: {input_path}")

    files = []
    for root, _dirs, filenames in os.walk(input_path):
        for filename in filenames:
            if os.path.splitext(filename)[1].lower() in supported_extensions:
                files.append(os.path.join(root, filename))
    files.sort()
    if not files:
        raise ValueError(f"No POD5 or FAST5 files found under: {input_path}")
    return files


def _decode_hdf5_text(value):
    if isinstance(value, np.ndarray) and value.size == 1:
        value = value.reshape(-1)[0]
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _fast5_read_id(signal_dataset, signal_path):
    """Find the read_id attribute, with group-name fallback for old FAST5 files."""
    group = signal_dataset.parent
    candidate_groups = []
    while group is not None:
        candidate_groups.append(group)
        if group.name == "/":
            break
        group = group.parent

    for candidate in candidate_groups:
        if "read_id" in candidate.attrs:
            read_id = _decode_hdf5_text(candidate.attrs["read_id"])
            if read_id:
                return read_id

    for part in reversed(signal_path.split("/")[:-1]):
        if part.lower().startswith("read_"):
            return part[5:]
    raise ValueError(f"Cannot determine read_id for FAST5 dataset: {signal_path}")


def iter_fast5_reads(fast5_path):
    """Yield (read_id, raw_signal) for single-read and multi-read FAST5 layouts."""
    if h5py is None:
        raise ImportError("FAST5 input requires h5py (`pip install h5py`).")

    with h5py.File(fast5_path, "r") as fast5_file:
        signal_paths = []

        def collect_raw_signal(name, obj):
            if not isinstance(obj, h5py.Dataset):
                return
            parts = name.split("/")
            is_multi_read_raw = len(parts) >= 2 and parts[-2:] == ["Raw", "Signal"]
            is_single_read_raw = (
                len(parts) >= 4
                and parts[-4] == "Raw"
                and parts[-3] == "Reads"
                and parts[-1] == "Signal"
            )
            if is_multi_read_raw or is_single_read_raw:
                signal_paths.append(name)

        fast5_file.visititems(collect_raw_signal)
        if not signal_paths:
            raise ValueError(f"No raw Signal dataset found in FAST5: {fast5_path}")

        for signal_path in sorted(signal_paths):
            try:
                signal_dataset = fast5_file[signal_path]
                read_id = _fast5_read_id(signal_dataset, signal_path)
                signal = np.asarray(signal_dataset[()], dtype=np.float32)
                if signal.ndim != 1:
                    signal = signal.reshape(-1)
                yield read_id, signal
            except Exception as exc:
                if "plugin" in str(exc).lower():
                    raise RuntimeError(
                        "Cannot decompress FAST5 signal data. Install "
                        "vbz-h5py-plugin for VBZ-compressed FAST5 files."
                    ) from exc
                logging.warning(
                    "Reader skip FAST5 dataset %s in %s due to error: %s",
                    signal_path,
                    fast5_path,
                    exc,
                )


def apply_m_tagger_with_eval_logic(
    seq,
    a_windows,
    m_frame_features,
    model,
    m_threshold,
):
    t_len = m_frame_features.size(0)
    final_seq_chars = list(seq)
    a_m_probs: list[float] = []
    pooled_features = []
    pooled_positions = []

    for j in range(len(seq)):
        if seq[j] != "A":
            continue
        if a_windows is None or j >= len(a_windows) or a_windows[j] is None:
            continue
        start_frame, end_frame = a_windows[j]
        start_frame = max(0, int(start_frame))
        end_frame = min(int(end_frame), int(t_len))
        if start_frame >= end_frame:
            continue
        pooled = m_frame_features[start_frame:end_frame].amax(dim=0)
        pooled_features.append(pooled)
        pooled_positions.append(j)

    if pooled_features:
        pooled_batch = torch.stack(pooled_features, dim=0)
        site_logits_2d = model.classify_m_from_pooled(pooled_batch)
        m_logits = site_logits_2d[:, 1] - site_logits_2d[:, 0]
        m_probs = torch.sigmoid(m_logits)
        for pos, prob in zip(pooled_positions, m_probs):
            prob_value = float(prob.item())
            a_m_probs.append(prob_value)
            if prob_value > m_threshold:
                final_seq_chars[pos] = "M"

    return "".join(final_seq_chars), a_m_probs


def decode_logits(
    actg_logits,
    m_frame_features,
    model,
    alphabet,
    beam_size,
    max_beam_size,
    m_threshold,
    move_mode=CTC_MOVE_MODE,
    a_window_left_extend=2,
    decode_workers=1,
):
    decoded = []
    a_m_probs: list[float] = []
    actg_alphabet = alphabet[:5]

    if decode_workers > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=decode_workers) as executor:
            futs = [
                executor.submit(
                    decode_actg_and_windows,
                    actg_logits[i],
                    actg_alphabet,
                    beam_size,
                    max_beam_size,
                    move_mode,
                    a_window_left_extend,
                )
                for i in range(actg_logits.shape[0])
            ]
            decode_results = [fut.result() for fut in futs]
    else:
        decode_results = [
            decode_actg_and_windows(
                actg_logits[i],
                alphabet=actg_alphabet,
                beam_size=beam_size,
                max_beam_size=max_beam_size,
                move_mode=move_mode,
                a_window_left_extend=a_window_left_extend,
            )
            for i in range(actg_logits.shape[0])
        ]

    for i, (seq, a_windows) in enumerate(decode_results):
        if not seq:
            decoded.append("")
            continue
        chunk_seq, chunk_a_probs = apply_m_tagger_with_eval_logic(
            seq=seq,
            a_windows=a_windows,
            m_frame_features=m_frame_features[i],
            model=model,
            m_threshold=m_threshold,
        )
        decoded.append(chunk_seq)
        a_m_probs.extend(chunk_a_probs)

    return "".join(decoded), a_m_probs


def predict_one_read(signal, model, device, args):
    med, mad = med_mad(signal)
    if mad <= 1e-8:
        mad = 1.0
    signal = (signal - med) / mad
    chunks = segment(signal.astype(np.float32), args.seq_len)

    seq_parts = []
    a_m_probs = []
    with torch.inference_mode():
        for i in range(0, chunks.shape[0], args.batch_size):
            batch = chunks[i : i + args.batch_size]
            events = torch.from_numpy(batch).to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=(args.use_amp and device.type == "cuda"),
            ):
                actg_output, m_frame_features = model(events)

            actg_logits = BasecallingModel.get_normalized_probs(
                actg_output,
                log_probs=False,
            ).contiguous()
            actg_logits = actg_logits.transpose(0, 1).cpu().numpy()

            chunk_seq, chunk_probs = decode_logits(
                actg_logits=actg_logits,
                m_frame_features=m_frame_features,
                model=model,
                alphabet=args.alphabet,
                beam_size=args.beam_size,
                max_beam_size=args.max_beam_size,
                m_threshold=args.m_threshold,
                move_mode=args.move_mode,
                a_window_left_extend=args.a_window_left_extend,
                decode_workers=args.decode_workers,
            )
            seq_parts.append(chunk_seq)
            a_m_probs.extend(chunk_probs)

    return "".join(seq_parts), a_m_probs


def iter_pod5_reads(pod5_path):
    if Pod5Reader is None:
        raise ImportError("POD5 input requires pod5 (`pip install pod5`).")
    with Pod5Reader(pod5_path) as reader:
        for read in reader.reads():
            try:
                yield str(read.read_id), read.signal.astype(np.float32)
            except Exception as exc:
                read_id = getattr(read, "read_id", "unknown")
                logging.warning("Reader skip POD5 read %s due to error: %s", read_id, exc)


def reader_worker(input_path, read_queue, debug):
    total_reads = 0
    try:
        input_files = get_input_files(input_path)
        for input_file in input_files:
            extension = os.path.splitext(input_file)[1].lower()
            if debug:
                logging.info("Reader processing %s: %s", extension[1:].upper(), input_file)
            try:
                if extension == ".pod5":
                    reads = iter_pod5_reads(input_file)
                elif extension == ".fast5":
                    reads = iter_fast5_reads(input_file)
                else:
                    continue

                for read_id, signal in reads:
                    read_queue.put((read_id, signal))
                    total_reads += 1
            except Exception as exc:
                logging.warning("Reader skip input file %s due to error: %s", input_file, exc)
    except Exception as exc:
        logging.error("Reader failed: %s", exc)
    finally:
        read_queue.put(None)
    if debug:
        logging.info("Reader finished, queued reads: %d", total_reads)


def predictor_worker(read_queue, result_queue, args):
    set_global_seed(args.seed)
    try:
        model, device = load_model(args)
    except Exception:
        logging.exception("Predictor failed to load the model")
        while read_queue.get() is not None:
            pass
        result_queue.put(None)
        raise

    while True:
        item = read_queue.get()
        if item is None:
            result_queue.put(None)
            break
        read_id, signal = item
        try:
            seq, a_m_probs = predict_one_read(signal, model, device, args)
            if args.reverse:
                seq = seq[::-1]
                a_m_probs = list(reversed(a_m_probs))
            result_queue.put((read_id, seq, a_m_probs))
        except Exception as exc:
            logging.warning("Predictor skip read %s due to error: %s", read_id, exc)


def writer_worker(result_queue, output_path, probs_path):
    total_reads = 0
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    probs_dir = os.path.dirname(probs_path)
    if probs_dir:
        os.makedirs(probs_dir, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as fout, open(
        probs_path, "w", encoding="utf-8"
    ) as fprob:
        fprob.write("read_id\ta_ordinal\tm_prob\n")
        while True:
            item = result_queue.get()
            if item is None:
                break
            read_id, seq, a_m_probs = item
            fout.write(f">{read_id}\n{seq}\n")
            for k, p in enumerate(a_m_probs, start=1):
                fprob.write(f"{read_id}\t{k}\t{p:.8g}\n")
            total_reads += 1
    logging.warning("Finished decode, total reads written: %d", total_reads)
    logging.warning("A->M probability log written: %s", probs_path)


def main(args):
    logging.basicConfig(
        level=logging.INFO if args.debug else logging.WARNING,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    resolve_prediction_paths(args)
    resolve_device(args.use_gpu)
    logging.info("RNA preset: %s", args.rna)
    logging.info("Input path: %s", args.input)
    logging.info("Model path: %s", args.model_path)
    set_global_seed(args.seed)
    probs_path = args.a_m_probs_out
    if probs_path is None:
        root, _ext = os.path.splitext(args.output)
        probs_path = root + ".a_m_probs.tsv"
    ctx = get_context("spawn")
    read_queue = ctx.Queue(maxsize=args.read_queue_size)
    result_queue = ctx.Queue(maxsize=args.result_queue_size)

    p_reader = ctx.Process(target=reader_worker, args=(args.input, read_queue, args.debug))
    p_predict = ctx.Process(target=predictor_worker, args=(read_queue, result_queue, args))
    p_writer = ctx.Process(target=writer_worker, args=(result_queue, args.output, probs_path))

    p_reader.start()
    p_predict.start()
    p_writer.start()

    p_reader.join()
    p_predict.join()
    p_writer.join()


def build_argument_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Decode POD5/FAST5 reads with dual-head CTC beam search and selectable "
            "CTC-move or forced-Viterbi M-site windows"
        )
    )
    parser.add_argument(
        "--rna",
        required=True,
        type=parse_rna_type,
        metavar="{RNA002,RNA004}",
        help="RNA chemistry preset; 002/004 aliases are also accepted",
    )
    parser.add_argument(
        "--modidec",
        action="store_true",
        help="use the bundled ModiDec input and checkpoint for the selected RNA preset",
    )
    parser.add_argument(
        "-i",
        "--input",
        default=None,
        type=str,
        help="POD5/FAST5 file or directory; not needed with --modidec",
    )
    parser.add_argument("-o", "--output", default="./result.fasta", type=str, help="output FASTA path")
    parser.add_argument(
        "-m",
        "--model_path",
        default=None,
        type=str,
        help="custom checkpoint path; overrides the selected RNA preset",
    )
    parser.add_argument("--alphabet", default="NACGTM", type=str, help="base alphabet")
    parser.add_argument("--batch_size", default=512, type=int, help="inference batch size")
    parser.add_argument("--seq_len", default=4096, type=int, help="signal segment length")
    parser.add_argument("--beam_size", default=10, type=int, help="default CTC beam size")
    parser.add_argument("--max_beam_size", default=30, type=int, help="max beam size retry when decode is empty")
    parser.add_argument("--reverse", dest="reverse", action="store_true", default=True, help="reverse output sequence")
    parser.add_argument("--no-reverse", dest="reverse", action="store_false", help="do not reverse output sequence")
    device_group = parser.add_mutually_exclusive_group()
    device_group.add_argument(
        "--use_gpu",
        "--gpu",
        dest="use_gpu",
        action="store_true",
        help="require and use a CUDA GPU (default)",
    )
    device_group.add_argument(
        "--cpu",
        dest="use_gpu",
        action="store_false",
        help="explicitly run inference on the CPU",
    )
    parser.set_defaults(use_gpu=True)
    amp_group = parser.add_mutually_exclusive_group()
    amp_group.add_argument(
        "--use_amp",
        dest="use_amp",
        action="store_true",
        help="enable AMP inference (default for RNA002)",
    )
    amp_group.add_argument(
        "--no_amp",
        "--no-amp",
        dest="use_amp",
        action="store_false",
        help="disable AMP inference (default for RNA004)",
    )
    parser.set_defaults(use_amp=None)
    parser.add_argument("--decode_workers", default=8, type=int, help="parallel CPU decode workers per read")
    parser.add_argument("--read_queue_size", default=32, type=int, help="max in-flight reads in input queue")
    parser.add_argument("--result_queue_size", default=32, type=int, help="max in-flight decode results in output queue")
    parser.add_argument("--seed", default=40, type=int, help="random seed")
    parser.add_argument("--debug", action="store_true", help="enable debug logs")
    parser.add_argument("--m_threshold", default=0.5, type=float, help="decision threshold for A-to-M tagging")
    move_group = parser.add_mutually_exclusive_group()
    move_group.add_argument(
        "--fast",
        dest="move_mode",
        action="store_const",
        const=CTC_MOVE_MODE,
        help="use CTC beam-search moves for A windows (default)",
    )
    move_group.add_argument(
        "--viterbi",
        dest="move_mode",
        action="store_const",
        const=VITERBI_MOVE_MODE,
        help="run forced-sequence CTC Viterbi alignment and use guarded A windows",
    )
    parser.set_defaults(move_mode=CTC_MOVE_MODE)
    parser.add_argument(
        "--a_window_left_extend",
        default=2,
        type=int,
        help="extra left extension for --viterbi A windows (default: 2)",
    )
    parser.add_argument(
        "--a-m-probs-out",
        default=None,
        type=str,
        help=(
            "TSV path: per read, each A in final FASTA order (after --reverse), "
            "1-based a_ordinal and m_prob from the A-site classifier. "
            "Default: <output_basename>.a_m_probs.tsv"
        ),
    )
    return parser


if __name__ == "__main__":
    main(build_argument_parser().parse_args())
