#!/usr/bin/env python3
"""Generate authoritative MVT_LQ vectors with VapourSynth MVTools v29."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

import vapoursynth as vs


WIDTH = 256
HEIGHT = 256
SHIFT = 9


def rgb(x: int, y: int) -> tuple[int, int, int]:
    return (x * 7 + y * 3) & 255, (x * 2 + y * 11) & 255, (x * 13 + y * 5) & 255


def yuv(red: int, green: int, blue: int) -> tuple[int, int, int]:
    y = max(0, min(255, (54 * red + 183 * green + 19 * blue + 128) >> 8))
    u = max(0, min(255, (-29 * red - 99 * green + 128 * blue + 32896) >> 8))
    v = max(0, min(255, (128 * red - 116 * green - 12 * blue + 32896) >> 8))
    return y, u, v


def motion_shift(x: int, y: int, pattern: str) -> int:
    if pattern == 'shift9':
        return SHIFT
    if y < HEIGHT // 2:
        return 9 if x < WIDTH // 2 else -7
    return 5 if x < WIDTH // 2 else 0


def make_planes(pattern: str | None) -> tuple[bytes, bytes, bytes]:
    if pattern == 'cut':
        rgba = [[((x * 17 + y * 19 + 37) & 255, (x * 23 + y * 7 + 91) & 255, (x * 5 + y * 29 + 13) & 255)
                 for x in range(WIDTH)] for y in range(HEIGHT)]
    elif pattern == 'bad-source':
        rgba = [[(0, 0, 0) for x in range(WIDTH)] for y in range(HEIGHT)]
    elif pattern == 'bad':
        rgba = [[(255, 255, 255) if x < 80 else (0, 0, 0)
                 for x in range(WIDTH)] for y in range(HEIGHT)]
    else:
        rgba = [[rgb(max(0, min(WIDTH - 1, x - (0 if pattern is None else motion_shift(x, y, pattern)))), y)
                 for x in range(WIDTH)] for y in range(HEIGHT)]
    luma = bytearray(WIDTH * HEIGHT)
    chroma_u = bytearray(WIDTH * HEIGHT // 4)
    chroma_v = bytearray(WIDTH * HEIGHT // 4)
    for y in range(HEIGHT):
        for x in range(WIDTH):
            luma[y * WIDTH + x] = yuv(*rgba[y][x])[0]
    for y in range(HEIGHT // 2):
        for x in range(WIDTH // 2):
            samples = [yuv(*rgba[y * 2 + dy][x * 2 + dx]) for dy in range(2) for dx in range(2)]
            chroma_u[y * (WIDTH // 2) + x] = (sum(sample[1] for sample in samples) + 2) >> 2
            chroma_v[y * (WIDTH // 2) + x] = (sum(sample[2] for sample in samples) + 2) >> 2
    return bytes(luma), bytes(chroma_u), bytes(chroma_v)


def copy_plane(frame: vs.VideoFrame, plane: int, data: bytes, width: int, height: int) -> None:
    destination = frame[plane].cast('B')
    stride = frame.get_stride(plane)
    for y in range(height):
        destination[y * stride:y * stride + width] = data[y * width:(y + 1) * width]


def read_plane(frame: vs.VideoFrame, plane: int, width: int, height: int) -> bytes:
    source = frame[plane].cast('B')
    stride = frame.get_stride(plane)
    return b''.join(bytes(source[y * stride:y * stride + width]) for y in range(height))


def make_clip(pattern: str) -> vs.VideoNode:
    planes = [make_planes('bad-source' if pattern == 'bad' else None), make_planes(pattern)]
    blank = vs.core.std.BlankClip(width=WIDTH, height=HEIGHT, format=vs.YUV420P8, length=2)

    def fill(n: int, f: vs.VideoFrame) -> vs.VideoFrame:
        output = f.copy()
        copy_plane(output, 0, planes[n][0], WIDTH, HEIGHT)
        copy_plane(output, 1, planes[n][1], WIDTH // 2, HEIGHT // 2)
        copy_plane(output, 2, planes[n][2], WIDTH // 2, HEIGHT // 2)
        return output

    return vs.core.std.ModifyFrame(blank, clips=blank, selector=fill)


def decode_vectors(blob: bytes, level_dimensions: list[tuple[int, int]]) -> list[dict[str, object]]:
    total_size, validity = struct.unpack_from('<ii', blob, 0)
    if total_size != len(blob) or validity != 1:
        raise RuntimeError(f'invalid vector blob: size={total_size}/{len(blob)}, validity={validity}')
    offset = 8
    decoded: list[dict[str, object]] = []
    for level, (block_width, block_height) in reversed(list(enumerate(level_dimensions))):
        plane_size = struct.unpack_from('<i', blob, offset)[0]
        expected_size = 4 + block_width * block_height * 16
        if plane_size != expected_size:
            raise RuntimeError(f'level {level}: plane size {plane_size} != {expected_size}')
        offset += 4
        vectors = []
        for _ in range(block_width * block_height):
            x, y, sad = struct.unpack_from('<iiq', blob, offset)
            vectors.append([x, y, sad])
            offset += 16
        decoded.append({'level': level, 'blockWidth': block_width, 'blockHeight': block_height, 'vectors': vectors})
    if offset != len(blob):
        raise RuntimeError(f'{len(blob) - offset} trailing vector bytes')
    return sorted(decoded, key=lambda item: int(item['level']))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--pattern', choices=['shift9', 'piecewise', 'cut', 'bad'], default='shift9')
    args = parser.parse_args()

    clip = make_clip(args.pattern)
    super_clip = vs.core.mv.Super(clip, hpad=16, vpad=16, pel=1, sharp=0, rfilter=2, chroma=True)
    analyse = vs.core.mv.Analyse(
        super_clip, blksize=32, overlap=0, search=2, searchparam=2, pelsearch=1,
        isb=True, chroma=True, truemotion=True, pnew=50, pzero=50,
        pglobal=0, badrange=24, meander=True,
    )
    recalculate = vs.core.mv.Recalculate(
        super_clip, analyse, thsad=200, smooth=1, blksize=16, overlap=0,
        search=2, searchparam=1, chroma=True, truemotion=True, pnew=50, meander=True,
    )
    analyse_forward = vs.core.mv.Analyse(
        super_clip, blksize=32, overlap=0, search=2, searchparam=2, pelsearch=1,
        isb=False, chroma=True, truemotion=True, pnew=50, pzero=50,
        pglobal=0, badrange=24, meander=True,
    )
    recalculate_forward = vs.core.mv.Recalculate(
        super_clip, analyse_forward, thsad=200, smooth=1, blksize=16, overlap=0,
        search=2, searchparam=1, chroma=True, truemotion=True, pnew=50, meander=True,
    )
    block_fps = vs.core.mv.BlockFPS(
        clip, super_clip, mvbw=recalculate, mvfw=recalculate_forward,
        num=48, den=1, mode=3, ml=100.0, blend=True,
    )

    analyse_frame = analyse.get_frame(0)
    recalculate_frame = recalculate.get_frame(0)
    block_fps_frame = block_fps.get_frame(1)
    block_fps_bytes = b''.join([
        read_plane(block_fps_frame, 0, WIDTH, HEIGHT),
        read_plane(block_fps_frame, 1, WIDTH // 2, HEIGHT // 2),
        read_plane(block_fps_frame, 2, WIDTH // 2, HEIGHT // 2),
    ])
    block_fps_path = args.output.with_suffix('.blockfps.yuv')
    block_fps_path.parent.mkdir(parents=True, exist_ok=True)
    block_fps_path.write_bytes(block_fps_bytes)
    analyse_levels = [(8, 8), (4, 4), (2, 2), (1, 1)]
    recalculate_levels = [(16, 16)]
    result = {
        'generator': {'vapourSynth': str(vs.core).splitlines()[2].strip(), 'mvtools': '29.0'},
        'input': {'width': WIDTH, 'height': HEIGHT, 'pattern': args.pattern, 'format': 'YUV420P8'},
        'analyse': decode_vectors(bytes(analyse_frame.props['MVTools_vectors']), analyse_levels),
        'recalculate': decode_vectors(bytes(recalculate_frame.props['MVTools_vectors']), recalculate_levels),
        'blockFps': {
            'mode': 3,
            'time256': 128,
            'file': block_fps_path.name,
            'bytes': len(block_fps_bytes),
            'sha256': hashlib.sha256(block_fps_bytes).hexdigest(),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, separators=(',', ':')), encoding='utf-8')


if __name__ == '__main__':
    main()
