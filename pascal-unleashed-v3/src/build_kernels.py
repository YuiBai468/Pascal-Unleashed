"""Build the release module and embedded codebooks using the archived encoders."""

import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent / 'work'
STAGE = WORK / 'pascal_stage6_v2'
if not STAGE.is_dir():
    STAGE = WORK / 'pascal_stage6'
CORRECTION_SCALE_LIMIT = 5
sys.path.insert(0, str(STAGE))
from cuda import compile_ptx
from plane_gpu import packed_table
from plane_lattice import build, line
from slide_gpu import lookup_tables


def emit(header, name, data):
    header.write(f'static const unsigned char {name}[] = {{\n')
    for start in range(0, len(data), 32):
        header.write(','.join(str(v) for v in data[start:start+32]) + ',\n')
    header.write('};\n')


def checked_ratio(book):
    a, b = book['weights']
    if not np.all(np.isfinite([a,b])) or min(a,b)<=0:
        raise ValueError('The weighted 4096 kernel requires positive finite weights')
    ratio = a/b
    if not 1 <= round(ratio) <= 31 or abs(ratio-round(ratio)) > 1e-6:
        raise ValueError('The weighted 4096 kernel requires a positive integral ratio at most 31')
    if any(book[side].dtype != np.int8 or book[side].ndim != 2
           or book[side].shape[1] != 2 or np.any(book[side] == -128) for side in ('a','b')):
        raise ValueError('The weighted 4096 kernel requires two signed byte lanes in [-127,127]')
    return ratio


def main():
    target = Path(sys.argv[1])
    target.mkdir(parents=True, exist_ok=True)
    (target / 'plain.ptx').write_bytes(bytes(compile_ptx((ROOT / 'native' / 'plain.cu').read_bytes())))
    names = ('plane_sm61.cu', 'packed_layout.cu', 'normal_slide.cu', 'slide_line_large.cu',
             'clip_ar2.cu', 'clip_csr.cu', 'clip_tail_tile.cu', 'dense08.cu')
    parts = [(STAGE / name).read_bytes() for name in names]
    parts.extend((ROOT.parent / 'work' / 'anima_p40' / name).read_bytes()
                 for name in ('anima_gemm.cu', 'model_tail.cu'))
    parts.append((ROOT / 'native' / 'runtime.cu').read_bytes())
    parts.insert(0, ('#define PU_WEIGHTED_4096_RUNTIME 1\n#define PU_AFFINE_4096_RUNTIME 1\n'
                     '#define PU_AFFINE_SEED_RUNTIME 1\n#define PU_AFFINE_CORRECTION_WARP 1\n'
                     '#define PU_AFFINE_DUAL_PREPARE 1\n#define PU_AFFINE_SCALE_FACTORS 1\n'
                     '#define PU_AFFINE_PANEL_ADDRESS 1\n#define PU_AFFINE_PAGE_ADDRESS 1\n#define PU_AFFINE_ROW_MAJOR_HEAD 1\n'
                     f'#define PU_AFFINE_SEED_SCALE_LIMIT {CORRECTION_SCALE_LIMIT}.f').encode('ascii'))
    parts.extend((ROOT.parent / 'work' / 'pascal_v2' / name).read_bytes()
                 for name in ('weighted_dp4a.cu','weighted_affine_groups.cu','weighted_affine_digit.cu',
                              'weighted_affine_seed.cu','weighted_affine_tail.cu'))
    parts.append((ROOT / 'native' / 'rect.cu').read_bytes())
    source = b'\n'.join(parts)
    (target / 'pascal_sm61.ptx').write_bytes(bytes(compile_ptx(source)))
    basis, pair_lut = build((3, 4, 5), .0025, 16)
    _, line_lut = line((3, 4), .0001, 16)
    v2_fast, v2_margin = lookup_tables(16, .002, .004)
    with (target / 'codebooks.h').open('w', encoding='ascii') as header:
        for name, data in [('basis', basis), ('pair_lut', packed_table(pair_lut)), ('line_lut', packed_table(line_lut))]:
            emit(header, name, np.ascontiguousarray(data).tobytes())
        for name, data in zip(('v2_pair_basis', 'v2_triplet_basis', 'v2_pair_lut', 'v2_triplet_lut'), v2_fast):
            emit(header, name, np.ascontiguousarray(data).tobytes())
        header.write(f'#define PU_FAST4096_MARGIN {v2_margin}\n')
        for name, path, cutoff in [('middle', STAGE / 'results' / 'asymmetric-stage10-3p45.npz', 3.45),
                                   ('precise', STAGE / 'results' / 'folded-lane-0.npz', 3.02),
                                   ('weighted', ROOT / 'native' / 'assets' / 'book-r13-c3.02.npz', 3.02)]:
            with np.load(path, allow_pickle=False) as book:
                config = json.loads(str(book['metadata']))
                cap = 127 * config['base']
                a, b = book['weights']
                if name == 'weighted':
                    checked_ratio(book)
                for side in ('a','b'):
                    emit(header, name + '_' + side, book[side].tobytes())
                header.write(f'static const Book {name} = {{{cap}, {len(book["a"])-1}, {cutoff:.8f}f, '
                             f'{a/b:.12e}f, {b*(cap/127)**2:.12e}f}};\n')
        with np.load(ROOT/'native/assets/refined.npz',allow_pickle=False) as book:
            settings = json.loads(str(book['metadata']))
            if (settings['width'],settings['centering']) != (64,'minimal') or book['a'].shape != book['b'].shape:
                raise ValueError('The affine 4096 packer requires matching 64-element minimal-offset codebooks')
            ratio = checked_ratio(book)
            main_ratio, main_weight = ratio,float(book['weights'][1])
            for side in ('a','b'):
                # Encode two residuals around the rounded input in one byte.
                if float(book['step'])!=1/256 or round(ratio)!=14:
                    raise ValueError('Expected 256 bins and 14:1')
                coarse=(np.arange(len(book[side]))+128)//256
                h,g=book[side].astype(np.int32).T-coarse
                assert min(h)>=-1 and max(h)<=2 and min(g)>=-20 and max(g)<=43
                packed=((h+1)|((g+20)<<2)).astype(np.uint8)
                emit(header,'affine_'+side,packed.tobytes())
            header.write(f'static const int affine_digits = {len(book["a"])-1};\n'
                         f'static const float affine_gain = {1/float(book["step"]):.12e}f;\n'
                         f'static const float affine_ratio = {ratio:.12e}f;\n'
                         f'static const float affine_weight = {book["weights"][1]:.12e}f;\n')
        # The 4096 packer uses an independent two-level table. The rectangular
        # path continues to use the original byte residuals at 256 bins.
        with np.load(ROOT/'native/assets/interval.npz',allow_pickle=False) as tbl:
            for key in ('a','b'):
                records=tbl[key]
                if records.dtype!=np.uint32 or records.shape!=(127*20+1,):
                    raise ValueError('Invalid interval table')
                i=np.arange(127*640+1,dtype=np.int64)
                bits=records[i>>5].astype(np.int64)
                delta=((bits>>16)&2047)^1024
                code=(bits+(delta-1024)*((i&31)>=(bits>>27)))&65535
                if code[0]!=128 or code[-1]!=32767 or np.any((code&255)==0) or np.any((code>>8)>127):
                    raise ValueError('Invalid signed pair in interval table')
                emit(header,'interval_'+key,records.tobytes())
        with np.load(ROOT/'native/assets/affine-correction-b6-r13.npz',allow_pickle=False) as book:
            settings = json.loads(str(book['metadata']))
            ratio = checked_ratio(book)
            weight = float(book['weights'][1])
            # Leaves room for the rounding of the FP32 scale factors and the seeded dot.
            seed_bound = 128*(round(ratio)+1)*CORRECTION_SCALE_LIMIT**2*weight/main_weight*1.00001
            bound = 127**2*(4096*(round(main_ratio)+1)+seed_bound)+round(main_ratio)
            if not (settings['width']==64 and settings['balance']==6 and book['a'].shape==book['b'].shape
                    and all(not np.any(book[side][0]) for side in ('a','b')) and 0<bound<2**31-1):
                raise ValueError('The affine correction codebook violates the 4096 accumulator bound')
            for side in ('a','b'):
                emit(header,'affine_seed_'+side,book[side].tobytes())
            header.write(f'static const int affine_seed_digits = {len(book["a"])-1};\n'
                         f'static const float affine_seed_gain = {1/float(book["step"]):.12e}f;\n'
                         f'static const int affine_seed_ratio = {round(ratio)};\n'
                         f'static const float affine_seed_weight = {weight:.12e}f;\n'
                         f'static const float affine_seed_balance = {float(settings["balance"]):.12e}f;\n')


if __name__ == '__main__':
    main()



