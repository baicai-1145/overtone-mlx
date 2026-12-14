"""Fused FP16 kernels for the MLX Metal backend. All tensors stay in MLX."""

from __future__ import annotations

import math
from functools import cache

import mlx.core as mx
import mlx.nn as nn


def _metal() -> bool:
    return mx.default_device().type == mx.gpu and mx.metal.is_available()


@cache
def _conv_kernel():
    # Each SIMD group computes an (8*M) x (8*N) tile. A pair of adjacent
    # four-channel outputs fills the eight columns of one matrix in the head.
    return mx.fast.metal_kernel(
        name="overtone_conv",
        input_names=["x", "weight", "bias"],
        output_names=["result"],
        source="""
            const uint start = thread_position_in_grid.x/32 * (M*8*STEP);
            uint offset = start*C, stride = 0;
            if (SPATIAL) {
                stride = x_shape[2];
                const uint w = stride-2, h = x_shape[1]-2;
                const uint row = start/w;
                offset = ((row+2*(row/h))*stride+start%w)*C;
            }
            constexpr int cols = SPATIAL ? 2+STEP : 1;
            constexpr int rows = SPATIAL ? 3 : 1;
            constexpr int block = STEP*8;
            simdgroup_float8x8 sums[M][N];
            for (int j=0; j<M; j++)
                for (int k=0; k<N; k++)
                    sums[j][k] = make_filled_simdgroup_matrix<float,8>(0.f);
            for (int base=0; base<C; base+=block) {
                #pragma clang loop unroll(full)
                for (int i=0; i<rows*cols*STEP; i++) {
                    const int pos = i/STEP, ch = base+(i%STEP)*8;
                    const uint src = offset+((pos/cols)*stride+pos%cols)*C+ch;
                    simdgroup_half8x8 a[M], b;
                    for (int j=0; j<M; j++)
                        simdgroup_load(a[j], x+src+j*8*STEP*C, STEP*C);
                    for (int k=0; k<N; k++) {
                        simdgroup_load(b, weight+(pos*C+ch)*N*8+k*8, N*8);
                        for (int j=0; j<M; j++)
                            simdgroup_multiply_accumulate(sums[j][k], a[j], b, sums[j][k]);
                    }
                }
            }
            for (int k=0; k<N; k++) {
                simdgroup_half8x8 add;
                simdgroup_load(add, bias+k*8, 0);
                for (int j=0; j<M; j++) {
                    simdgroup_half8x8 out;
                    for (int i=0; i<2; i++) {
                        half v = half(sums[j][k].thread_elements()[i]);
                        out.thread_elements()[i] = v+add.thread_elements()[i];
                    }
                    simdgroup_store(out, result+(start/STEP+j*8)*N*8+k*8, N*8);
                }
            }
        """,
    )


class IOConv(nn.Conv2d):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__(in_ch, out_ch, 3, padding=1)

    def __call__(self, x: mx.array) -> mx.array:
        batch, bands, frames, channels = x.shape
        outputs = self.weight.shape[0]
        if channels == 8 and outputs in (48, 64):
            step, tiles = 1, (2 if outputs == 48 else 1)
        elif channels == 48 and outputs == 4:
            step, tiles = 2, 4
        else:
            return super().__call__(x)
        if (
            frames % (8 * tiles * step) or channels != self.weight.shape[-1]
            or not (x.dtype == self.weight.dtype == self.bias.dtype == mx.float16) or not _metal()
        ):
            return super().__call__(x)
        padded = mx.pad(x, [(0, 0), (1, 1), (1, 1), (0, 0)])
        weight, bias = self.weight.transpose(1, 2, 3, 0), self.bias
        if step == 2:
            # Two neighboring frames share a 3x4 patch. Offset the second
            # filter by one frame so the eight outputs form a full matrix tile.
            weight = mx.pad(weight, [(0, 0), (1, 1), (0, 0), (0, 0)])
            weight = mx.concatenate([weight[:, 1:], weight[:, :-1]], axis=-1)
            bias = mx.concatenate([bias, bias])
        y, = _conv_kernel()(
            inputs=[padded, weight, bias],
            template=[("M", tiles), ("N", bias.size // 8), ("C", channels), ("STEP", step),
                      ("SPATIAL", True)],
            grid=(batch * bands * frames * 4 // (tiles * step), 1, 1), threadgroup=(128, 1, 1),
            output_shapes=[(batch, bands, frames, outputs)], output_dtypes=[x.dtype],
        )
        return y


def project(x: mx.array, weight: mx.array, bias: mx.array) -> mx.array:
    """Apply a decoder skip projection with the bias added after FP16 rounding."""
    rows = x.size // x.shape[-1]
    if (
        weight.shape == (48, 96) and bias.shape == (48,) and x.shape[-1] == 96
        and rows % 16 == 0 and x.dtype == weight.dtype == bias.dtype == mx.float16 and _metal()
    ):
        # Six complete 8-column tiles avoid padding the 48 channels to 64.
        out, = _conv_kernel()(
            inputs=[x, weight.T, bias],
            template=[("M", 2), ("N", 6), ("C", 96), ("STEP", 1), ("SPATIAL", False)],
            grid=(rows * 2, 1, 1), threadgroup=(128, 1, 1),
            output_shapes=[(*x.shape[:-1], 48)], output_dtypes=[x.dtype],
        )
        return out
    return x @ weight.T + bias


@cache
def _swiglu_kernel():
    # Compute matching 32x16 tiles of the two projections in registers.
    return mx.fast.metal_kernel(
        name="overtone_project_swiglu",
        input_names=["x", "weight"],
        output_names=["out"],
        source="""
            const uint row = thread_position_in_grid.x/32*32;
            const uint col = thread_position_in_grid.y*16;
            simdgroup_float8x8 sums[4][4];
            for (int j=0; j<4; j++)
                for (int k=0; k<4; k++)
                    sums[j][k]=make_filled_simdgroup_matrix<float,8>(0.f);
            #pragma clang loop unroll_count(4)
            for (int p=0; p<K; p+=8) {
                simdgroup_half8x8 a[4], b;
                for (int j=0; j<4; j++) simdgroup_load(a[j], x+(row+j*8)*K+p, K);
                for (int k=0; k<4; k++) {
                    simdgroup_load(b, weight+p*2*D+col+(k%2)*8+(k/2)*D, 2*D);
                    for (int j=0; j<4; j++)
                        simdgroup_multiply_accumulate(sums[j][k], a[j], b, sums[j][k]);
                }
            }
            for (int j=0; j<4; j++) {
                for (int k=0; k<2; k++) {
                    simdgroup_half8x8 val;
                    for (int i=0; i<2; i++) {
                        half a=half(sums[j][k].thread_elements()[i]);
                        half b=half(sums[j][k+2].thread_elements()[i]);
                        // Round the sigmoid before multiplying, as in MLX SiLU.
                        auto s=1/(1+metal::precise::exp(metal::abs(a)));
                        val.thread_elements()[i]=(a*half(a<0 ? s : 1-s))*b;
                    }
                    simdgroup_store(val, out+(row+j*8)*D+col+k*8, D);
                }
            }
        """,
    )


def project_swiglu(x: mx.array, weight: mx.array) -> mx.array:
    dim = x.shape[-1]
    rows = x.size // dim
    hidden = weight.shape[0] // 2
    if (
        weight.shape in ((1792, 320), (2048, 384)) and weight.shape[1] == dim
        and rows % 32 == 0 and x.dtype == weight.dtype == mx.float16 and _metal()
    ):
        out, = _swiglu_kernel()(
            inputs=[x, weight.T], template=[("K", dim), ("D", hidden)],
            grid=(rows, hidden // 16, 1), threadgroup=(128, 1, 1),
            output_shapes=[(*x.shape[:-1], hidden)], output_dtypes=[x.dtype],
        )
        return out
    a, b = mx.split(x @ weight.T, 2, axis=-1)
    return nn.silu(a) * b


@cache
def _upsample_kernel():
    # Produce both halves of the decoder input in one pass. Only the first
    # and last rows of each four-row group need a neighboring band.
    return mx.fast.metal_kernel(
        name="overtone_upsample_skip",
        input_names=["rows", "bias", "skip"],
        output_names=["result"],
        source="""
            const uint bands = rows_shape[1], frames = rows_shape[2], c = rows_shape[3]/12;
            const uint id = thread_position_in_grid.x;
            const uint pixel = id/c, ch = id%c;
            const uint row = pixel/frames, phase = row%4;
            const uint band = (row/4)%bands;
            const uint src = ((row/4)*frames+pixel%frames)*3*c+ch;
            const uint dst = pixel*2*c+ch;
            const device half4* r = (const device half4*)rows;
            half4 a = 0, b = r[src+c]+((const device half4*)bias)[ch], d = 0;
            if (phase != 0 || band != 0)
                a = r[phase == 0 ? src-3*frames*c : src];
            if (phase != 3 || band != bands-1)
                d = r[phase == 3 ? src+(3*frames+2)*c : src+2*c];
            ((device half4*)result)[dst] = a+b+d;
            ((device half4*)result)[dst+c] = ((const device half4*)skip)[id];
        """,
    )


def expand_rows(rows: mx.array, bias: mx.array, factor: int, skip: mx.array | None) -> mx.array:
    batch, bands, frames, _ = rows.shape
    if (
        factor == 4 and skip is not None and bias.size % 4 == 0
        and rows.dtype == skip.dtype == bias.dtype == mx.float16
        and skip.shape == (batch, 4 * bands, frames, bias.size) and _metal()
    ):
        out, = _upsample_kernel()(
            inputs=[rows, bias, skip], grid=(skip.size // 4, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(*skip.shape[:-1], 2 * bias.size)], output_dtypes=[rows.dtype],
        )
        return out

    top, center, bottom = mx.split(rows, 3, axis=-1)
    center = center + bias
    prev = mx.pad(top, [(0, 0), (1, 0), (0, 0), (0, 0)])[:, :-1]
    following = mx.pad(bottom, [(0, 0), (0, 1), (0, 0), (0, 0)])[:, 1:]
    first = prev + center + bottom
    middle = top + center + bottom
    last = top + center + following
    expanded = mx.stack([first] + [middle] * (factor - 2) + [last], axis=2)
    y = expanded.reshape(batch, bands * factor, frames, -1)
    return y if skip is None else mx.concatenate([y, skip], axis=-1)


@cache
def _group_kernels():
    # One SIMD group per channel group. Read pairs of adjacent channels from
    # NHWC directly so the full activation never has to be transposed.
    layout = """
        const uint pairs = x_shape[3] / 16;
        const uint pixels = x_shape[1] * x_shape[2];
    """
    partial = mx.fast.metal_kernel(
        name="overtone_group_moments",
        input_names=["x"],
        output_names=["moments"],
        source=layout + """
            const uint group = thread_position_in_threadgroup.x / 32;
            const uint lane = thread_position_in_threadgroup.x % 32;
            const uint batch = thread_position_in_grid.z;
            const uint tile = thread_position_in_grid.y;
            const uint pos = tile * 512;
            const uint end = min(512u, pixels-pos) * pairs;
            const device half2* ptr = (const device half2*)x + ((batch*pixels+pos)*8 + group)*pairs;
            float2 s(0), q(0);
            for (uint j=lane; j<end; j+=32) {
                float2 v = float2(ptr[j/pairs*(8*pairs) + j%pairs]);
                s += v;
                q += v*v;
            }
            float sum = simd_sum(s.x+s.y);
            float squares = simd_sum(q.x+q.y);
            if (!lane) {
                uint i = ((batch*((pixels+511)/512)+tile)*8+group)*2;
                moments[i] = sum;
                moments[i+1] = squares;
            }
        """,
    )
    activate = mx.fast.metal_kernel(
        name="overtone_group_silu",
        input_names=["x", "weight", "bias", "shift", "scale", "moments"],
        output_names=["result"],
        source=layout + """
            const uint id = thread_position_in_grid.x;
            const uint batch = thread_position_in_grid.y;
            const uint ch = id%(8*pairs);
            const uint i = (batch*8+ch/pairs)*2;
            const uint offset = id+batch*pixels*8*pairs;
            const float norm = 1.0f / float(pixels*2*pairs);
            const float mu = moments[i] * norm;
            const float inv = metal::rsqrt(max(0.0f, moments[i+1]*norm-mu*mu)+1e-5f);
            const half2 v = ((const device half2*)x)[offset];
            const half2 a = ((const device half2*)weight)[ch];
            const half2 b = ((const device half2*)bias)[ch];
            half2 h = half2((float2(v)-mu)*inv)*a+b;
            if (FILM) {
                const uint j = batch*8*pairs+ch;
                h = h * (1 + ((const device half2*)scale)[j]) + ((const device half2*)shift)[j];
            }
            ((device half2*)result)[offset] = h * half2(1.0f/(1.0f+metal::exp(-float2(h))));
        """,
    )
    return partial, activate


def _group_inputs(x: mx.array, norm: nn.GroupNorm, film):
    batch, height, width, channels = x.shape
    shift, scale = film if film is not None else (norm.bias, norm.weight)
    if (
        channels % 16 or norm.num_groups != 8 or norm.eps != 1e-5
        or any(a.dtype != mx.float16 for a in (x, norm.weight, norm.bias, shift, scale))
        or not _metal()
    ):
        return None

    partial, _ = _group_kernels()
    tiles = (height * width + 511) // 512
    stats, = partial(
        inputs=[x], grid=(256, tiles, batch), threadgroup=(256, 1, 1),
        output_shapes=[(batch, tiles, 8, 2)], output_dtypes=[mx.float32],
    )
    return [x, norm.weight, norm.bias, shift, scale, mx.sum(stats, axis=1)]


def group_silu(x: mx.array, norm: nn.GroupNorm, film=None) -> mx.array:
    inputs = _group_inputs(x, norm, film)
    if inputs is None:
        y = norm(x)
        if film is not None:
            shift, scale = film
            y = y * (1 + scale) + shift
        return nn.silu(y)

    batch, height, width, channels = x.shape
    _, activate = _group_kernels()
    y, = activate(
        inputs=inputs,
        template=[("FILM", film is not None)],
        grid=(height * width * channels // 2, batch, 1), threadgroup=(256, 1, 1),
        output_shapes=[x.shape], output_dtypes=[x.dtype],
    )
    return y


@cache
def _qkv_kernel():
    # Project 16 tokens of a single head, then change the lane layout so
    # a SIMD group can reduce all 64 channels of a token without a global copy.
    return mx.fast.metal_kernel(
        name="overtone_project_qkv",
        input_names=["x", "weight", "qw", "kw", "cs", "sn"],
        output_names=["q", "k", "v"],
        source="""
            const uint j = thread_position_in_grid.x;
            const uint head = thread_position_in_grid.y%HEADS;
            const uint kind = thread_position_in_grid.y/HEADS;
            const uint col = thread_position_in_grid.y*64;
            const uint B = x_shape[0], W = x_shape[1];
            const uint start = j/32*16;
            // Shift the final tile in bounds, then store only its new rows.
            const uint row = TAIL ? min(start, B*W-16) : start;
            simdgroup_float8x8 sums[2][8];
            for (int i=0; i<2; i++)
                for (int t=0; t<8; t++)
                    sums[i][t]=make_filled_simdgroup_matrix<float,8>(0.f);
            #pragma clang loop unroll_count(2)
            for (int p=0; p<D; p+=8) {
                simdgroup_half8x8 a[2], b;
                for (int i=0; i<2; i++) simdgroup_load(a[i], x+(row+i*8)*D+p, D);
                for (int t=0; t<8; t++) {
                    simdgroup_load(b, weight+p*D*3+col+t*8, D*3);
                    for (int i=0; i<2; i++)
                        simdgroup_multiply_accumulate(sums[i][t], a[i], b, sums[i][t]);
                }
            }

            threadgroup half tmp[4*16*64];
            const uint offset = thread_position_in_threadgroup.x/32*16*64;
            for (int i=0; i<2; i++)
                for (int t=0; t<8; t++) {
                    simdgroup_half8x8 out;
                    for (int l=0; l<2; l++) out.thread_elements()[l]=half(sums[i][t].thread_elements()[l]);
                    simdgroup_store(out, tmp+offset+i*8*64+t*8, 64);
                }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const uint lane = j%32;
            device half* dst = kind==0 ? q : kind==1 ? k : v;
            const device half* norm = kind==0 ? qw : kw;
            const float2 scale(norm[lane], norm[lane+32]);
            #pragma clang loop unroll(full)
            for (int r=0; r<16; r++) {
                if (TAIL && row+r < start) continue;
                uint batch = ROPE ? (row+r)/W : (row+r)%W;
                uint tok = ROPE ? (row+r)%W : (row+r)/W;
                uint target = ((batch*HEADS+head)*(ROPE ? W : B)+tok)*64+lane;
                uint src = offset+r*64+lane;
                float2 z(tmp[src], tmp[src+32]);
                if (kind!=2) {
                    z *= metal::rsqrt(simd_sum(dot(z,z))*(1.f/64)+1e-6f);
                    z *= scale;
                    if (ROPE) {
                        float c=cs[tok*32+lane], s=sn[tok*32+lane];
                        z=z*c+float2(-z.y,z.x)*s;
                    }
                }
                dst[target]=half(z.x);
                dst[target+32]=half(z.y);
            }
        """,
    )


def project_qkv(x: mx.array, weight: mx.array, q_norm: nn.RMSNorm, k_norm: nn.RMSNorm, rope: bool):
    batch, length, dim = x.shape
    width = q_norm.weight.size
    heads = dim // width
    rows = batch * length
    if (
        width != 64 or rows < 16 or weight.shape != (3 * dim, dim)
        or not (x.dtype == weight.dtype == q_norm.weight.dtype == k_norm.weight.dtype == mx.float16)
        or not _metal()
    ):
        qkv = (x @ weight.T).reshape(batch, length, 3, heads, width)
        q = q_norm(qkv[:, :, 0]).swapaxes(1, 2)
        k = k_norm(qkv[:, :, 1]).swapaxes(1, 2)
        if rope:
            q = mx.fast.rope(q, width, traditional=False, base=10000, scale=1, offset=0)
            k = mx.fast.rope(k, width, traditional=False, base=10000, scale=1, offset=0)
        return q, k, qkv[:, :, 2].swapaxes(1, 2)

    cs = sn = q_norm.weight
    if rope:
        freq = mx.exp(mx.arange(32, dtype=mx.float32) * (-math.log(10000) / 32))
        angle = mx.arange(length, dtype=mx.float32)[:, None] * freq
        cs, sn = mx.cos(angle), mx.sin(angle)
    else:
        # Frequency attention can read the original band-major storage and
        # transpose on output, avoiding a contiguous copy before projection.
        x = x.swapaxes(0, 1)
    shape = (batch, heads, length, width)
    return _qkv_kernel()(
        inputs=[x, weight.T, q_norm.weight, k_norm.weight, cs, sn],
        template=[("D", dim), ("HEADS", heads), ("ROPE", rope), ("TAIL", rows % 16 != 0)],
        grid=((rows + 15) // 16 * 32, 3 * heads, 1), threadgroup=(128, 1, 1),
        output_shapes=[shape] * 3, output_dtypes=[x.dtype] * 3,
    )


@cache
def _residual_kernel():
    # Keep eight Winograd F(4x4, 3x3) tiles in threadgroup memory. Slicing the
    # channels keeps both transforms within 27 KiB of shared storage.
    return mx.fast.metal_kernel(
        name="overtone_residual",
        input_names=["x", "weight", "bias", "shift", "scale", "moments", "filters", "out_bias", "residual"],
        output_names=["out"],
        header="""
            inline void transform(thread float* a) {
                float p = a[4]-4*a[2], q = a[3]-4*a[1];
                float r = a[4]-a[2], s = 2*(a[3]-a[1]);
                a[0] = 4*a[0]-5*a[2]+a[4];
                a[5] = 4*a[1]-5*a[3]+a[5];
                a[1] = p+q;
                a[2] = p-q;
                a[3] = r+s;
                a[4] = r-s;
            }

            inline float4 inverse_row(thread float* a) {
                float p = a[1]+a[2], q = a[1]-a[2];
                float r = a[3]+a[4], s = 2*(a[3]-a[4]);
                return float4(a[0]+p+r, q+s, p+4*r, q+4*s+a[5]);
            }
        """,
        source="""
            constexpr int slice = OC == 64 ? 32 : 48;
            constexpr int stride = 8 * slice;
            constexpr int slots = 36 / WARPS;
            threadgroup half tiles[36 * stride];
            const uint tid = thread_position_in_threadgroup.x;
            const uint warp = tid/32;
            const uint H = x_shape[1], W = x_shape[2];
            const uint tile = threadgroup_position_in_grid.x*8 + tid/slice;
            const uint left = tile%(W/4)*4, top = tile/(W/4)*4;
            simdgroup_float8x8 sums[slots][OC/8];
            for (int j=0; j<slots; j++)
                for (int k=0; k<OC/8; k++)
                    sums[j][k] = make_filled_simdgroup_matrix<float,8>(0.f);

            #pragma clang loop unroll(full)
            for (int base=0; base<IC; base+=slice) {
                if (tid < stride) {
                    const uint ch = base+tid%slice;
                    const uint group = ch/(IC/8)*2;
                    const float norm = 1.f/float(H*W*(IC/8));
                    const float mu = moments[group]*norm;
                    const float inv = metal::rsqrt(max(0.f, moments[group+1]*norm-mu*mu)+1e-5f);
                    float z[6][6];
                    #pragma clang loop unroll(full)
                    for (int h=0; h<6; h++) {
                        #pragma clang loop unroll(full)
                        for (int w=0; w<6; w++) {
                            uint row=top+h-1, col=left+w-1;
                            const bool valid = row<H && col<W;
                            half v = valid ? x[(row*W+col)*IC+ch] : half(0);
                            v = half((float(v)-mu)*inv)*weight[ch]+bias[ch];
                            if (FILM) v = v*(1+scale[ch])+shift[ch];
                            v *= half(1.f/(1.f+metal::exp(-float(v))));
                            z[h][w] = valid ? float(v) : 0.f;
                        }
                        transform(z[h]);
                    }
                    #pragma clang loop unroll(full)
                    for (int w=0; w<6; w++) {
                        float v[6];
                        for (int h=0; h<6; h++) v[h]=z[h][w];
                        transform(v);
                        for (int h=0; h<6; h++) tiles[(h*6+w)*stride+tid]=half(v[h]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // Each SIMD group owns two or three of the 36 matrix products.
                #pragma clang loop unroll(full)
                for (int j=0; j<slots; j++) {
                    const uint coord = j*WARPS+warp;
                    #pragma clang loop unroll(full)
                    for (int p=0; p<slice; p+=8) {
                        // Match MLX's tail-first accumulation for K=48.
                        const int c = IC==48 ? (p+32)%48 : p;
                        simdgroup_half8x8 a, b;
                        simdgroup_load(a, tiles+coord*stride+c, slice);
                        for (int k=0; k<OC/8; k++) {
                            simdgroup_load(b, filters+(coord*IC+base+c)*OC+k*8, OC);
                            simdgroup_multiply_accumulate(sums[j][k], a, b, sums[j][k]);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            #pragma clang loop unroll(full)
            for (int base=0; base<OC; base+=slice) {
                for (int j=0; j<slots; j++) {
                    const uint coord = j*WARPS+warp;
                    for (int k=0; k<slice/8; k++) {
                        simdgroup_half8x8 a;
                        for (int t=0; t<2; t++)
                            a.thread_elements()[t]=half(sums[j][base/8+k].thread_elements()[t]);
                        simdgroup_store(a, tiles+coord*stride+k*8, slice);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < stride) {
                    const uint ch = base+tid%slice;
                    float4 z[6];
                    #pragma clang loop unroll(full)
                    for (int h=0; h<6; h++) {
                        float v[6];
                        for (int w=0; w<6; w++) v[w]=tiles[(h*6+w)*stride+tid];
                        z[h]=inverse_row(v);
                    }
                    #pragma clang loop unroll(full)
                    for (int w=0; w<4; w++) {
                        float v[6];
                        for (int h=0; h<6; h++) v[h]=z[h][w];
                        float4 a=inverse_row(v);
                        for (int h=0; h<4; h++) {
                            uint dst=((top+h)*W+left+w)*OC+ch;
                            half val=half(a[h])+out_bias[ch];
                            out[dst]=ADD ? val+residual[dst] : val;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        """,
    )


class ResidualConv(nn.Conv2d):
    """Stride-one, same-padded 3x3 convolution for the residual blocks."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__(in_ch, out_ch, 3, padding=1)
        self._tiles = None

    def prepare(self) -> mx.array | None:
        # Keep the original kernel for partial windows. MLX's built-in convolution
        # is faster at the larger channel counts on M4.
        w = self.weight
        if (
            w.dtype != mx.float16 or (w.shape[-1], w.shape[0]) not in ((48, 48), (96, 48), (64, 64), (96, 96))
            or not _metal()
        ):
            return None
        g = mx.array([
            [1/4, 0, 0], [-1/6, -1/6, -1/6], [-1/6, 1/6, -1/6],
            [1/24, 1/12, 1/6], [1/24, -1/12, 1/6], [0, 0, 1],
        ])
        transformed = g @ w.transpose(0, 3, 1, 2).astype(mx.float32) @ g.T
        tiles = transformed.transpose(2, 3, 1, 0).reshape(36, w.shape[3], w.shape[0])
        self._tiles = mx.contiguous(tiles.astype(w.dtype))
        return self._tiles

    def activated(self, x: mx.array, norm: nn.GroupNorm, film=None, residual: mx.array | None = None) -> mx.array:
        """Fold the activation and optional residual into the two tile transforms."""
        batch, h, w, channels = x.shape
        out_ch = self.weight.shape[0]
        inputs = None
        if (
            self._tiles is not None and batch == 1 and h % 4 == w % 4 == 0 and h * w % 128 == 0
            and (residual is None or (residual.shape == (1, h, w, out_ch) and residual.dtype == x.dtype))
        ):
            inputs = _group_inputs(x, norm, film)
        if inputs is None:
            y = self(group_silu(x, norm, film))
            return y if residual is None else residual + y

        # More SIMD groups keep the 96-channel accumulators from spilling.
        warps = 18 if out_ch == 96 else 12
        out, = _residual_kernel()(
            inputs=[*inputs, self._tiles, self.bias, self.bias if residual is None else residual],
            template=[("IC", channels), ("OC", out_ch), ("WARPS", warps),
                      ("FILM", film is not None), ("ADD", residual is not None)],
            grid=(h * w // 128 * warps * 32, 1, 1), threadgroup=(warps * 32, 1, 1),
            output_shapes=[(1, h, w, out_ch)], output_dtypes=[x.dtype],
        )
        return out
