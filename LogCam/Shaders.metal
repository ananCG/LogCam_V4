#include <metal_stdlib>
using namespace metal;

struct Params {
    int profile;
    float gain;
};

struct BlurParams {
    float focusInv;
    float k;
    float maxR;
    int enabled;
};

constant float kScale = 65535.0 / 64.0;

static float hlgToScene(float e) {
    e = clamp(e, 0.0, 1.0);
    const float a = 0.17883277;
    const float b = 0.28466892;
    const float c = 0.55991073;
    return e <= 0.5 ? (e * e) / 3.0 : (exp((e - c) / a) + b) / 12.0;
}

static float slog3(float x) {
    if (x >= 0.01125) {
        return (420.0 + log10((x + 0.01) / 0.19) * 261.5) / 1023.0;
    }
    return (x * (171.2102946929 - 95.0) / 0.01125 + 95.0) / 1023.0;
}

static float vlog(float x) {
    if (x < 0.01) {
        return 5.6 * x + 0.125;
    }
    return 0.241514 * log10(x + 0.00873) + 0.598206;
}

static float applelog(float x) {
    const float rt = 0.01;
    const float r0 = -0.05641088;
    const float c = 47.28711236;
    const float beta = 0.00964052;
    const float gamma = 0.08550479;
    const float delta = 0.69336945;
    if (x >= rt) {
        return gamma * log2(x + beta) + delta;
    }
    if (x >= r0) {
        float d = x - r0;
        return c * d * d;
    }
    return 0.0;
}

static float encode(float x, int profile) {
    if (profile == 0) return slog3(x);
    if (profile == 1) return vlog(x);
    return applelog(x);
}

static float cocPx(float d, constant BlurParams &b) {
    if (d < 0.05) return 0.0;
    return min(b.maxR, b.k * fabs(1.0 / d - b.focusInv));
}

static float3 sampleYCC(texture2d<float> tY, texture2d<float> tC, float2 uv) {
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    float y = (tY.sample(s, uv).r * kScale - 64.0) / 876.0;
    float2 c = tC.sample(s, uv).rg * kScale;
    return float3(y, (c.x - 512.0) / 896.0, (c.y - 512.0) / 896.0);
}

static float3 fetchYCC(texture2d<float> tY, texture2d<float> tC, texture2d<float> tD,
                       float2 uv, float2 size, constant BlurParams &b) {
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    float3 center = sampleYCC(tY, tC, uv);
    if (b.enabled == 0) return center;
    float r0 = cocPx(tD.sample(s, uv).r, b);
    if (r0 < 0.7) return center;
    float3 acc = center;
    float wsum = 1.0;
    for (int i = 0; i < 20; i++) {
        float a = float(i) * 2.39996323;
        float rr = sqrt((float(i) + 0.5) / 20.0);
        float2 off = float2(cos(a), sin(a)) * rr * r0;
        float2 uvT = uv + off / size;
        float rT = cocPx(tD.sample(s, uvT).r, b);
        float w = clamp(rT / r0, 0.05, 1.0);
        acc += sampleYCC(tY, tC, uvT) * w;
        wsum += w;
    }
    return acc / wsum;
}

kernel void depthPrep(texture2d<float, access::read> src [[texture(0)]],
                      texture2d<float, access::write> dst [[texture(1)]],
                      constant float &fb [[buffer(0)]],
                      uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
    float v = src.read(gid).r;
    if (!isfinite(v) || v < 0.15) v = fb;
    dst.write(float4(v, 0.0, 0.0, 1.0), gid);
}

kernel void logConvert(texture2d<float> inY [[texture(0)]],
                       texture2d<float> inC [[texture(1)]],
                       texture2d<float, access::write> outY [[texture(2)]],
                       texture2d<float, access::write> outC [[texture(3)]],
                       texture2d<float> inD [[texture(4)]],
                       constant Params &p [[buffer(0)]],
                       constant BlurParams &b [[buffer(1)]],
                       uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= outC.get_width() || gid.y >= outC.get_height()) return;

    float2 size = float2(float(inY.get_width()), float(inY.get_height()));
    float sumCb = 0.0;
    float sumCr = 0.0;

    for (uint i = 0; i < 4; i++) {
        uint2 pos = gid * 2 + uint2(i & 1, i >> 1);
        float2 uv = (float2(float(pos.x), float(pos.y)) + 0.5) / size;
        float3 ycc = fetchYCC(inY, inC, inD, uv, size, b);
        float y = ycc.x;
        float cb = ycc.y;
        float cr = ycc.z;

        float3 e;
        e.r = y + 1.4746 * cr;
        e.b = y + 1.8814 * cb;
        e.g = (y - 0.2627 * e.r - 0.0593 * e.b) / 0.6780;

        float3 o = e;
        if (p.profile != 3) {
            float3 s = float3(hlgToScene(e.r), hlgToScene(e.g), hlgToScene(e.b)) * 3.77 * p.gain;
            o = float3(encode(s.r, p.profile), encode(s.g, p.profile), encode(s.b, p.profile));
        }
        o = clamp(o, 0.0, 1.0);

        float yo = 0.2627 * o.r + 0.6780 * o.g + 0.0593 * o.b;
        sumCb += (o.b - yo) / 1.8814;
        sumCr += (o.r - yo) / 1.4746;
        outY.write(float4((yo * 876.0 + 64.0) / kScale, 0.0, 0.0, 1.0), pos);
    }

    float cbo = sumCb * 0.25;
    float cro = sumCr * 0.25;
    outC.write(float4((cbo * 896.0 + 512.0) / kScale, (cro * 896.0 + 512.0) / kScale, 0.0, 1.0), gid);
}

struct DisplayParams {
    int mode;
    int profile;
    float gain;
    int lutSize;
};

struct VOut {
    float4 pos [[position]];
    float2 uv;
};

vertex VOut monitorVertex(uint vid [[vertex_id]]) {
    float2 p = float2(float((vid << 1) & 2), float(vid & 2));
    VOut o;
    o.pos = float4(p * 2.0 - 1.0, 0.0, 1.0);
    o.uv = float2(p.x, 1.0 - p.y);
    return o;
}

static float3 viewTransform(float3 sc) {
    float3 lin = float3(1.6605 * sc.r - 0.5876 * sc.g - 0.0728 * sc.b,
                        -0.1246 * sc.r + 1.1329 * sc.g - 0.0083 * sc.b,
                        -0.0182 * sc.r - 0.1006 * sc.g + 1.1187 * sc.b);
    lin = max(lin, float3(0.0)) * 1.3;
    const float w = 3.77;
    lin = lin * (1.0 + lin / (w * w)) / (1.0 + lin);
    float3 hi = 1.055 * pow(lin, float3(1.0 / 2.4)) - 0.055;
    float3 lo = lin * 12.92;
    return select(lo, hi, lin > float3(0.0031308));
}

fragment float4 monitorFragment(VOut in [[stage_in]],
                                texture2d<float> texY [[texture(0)]],
                                texture2d<float> texC [[texture(1)]],
                                texture3d<float> lut [[texture(2)]],
                                texture2d<float> depth [[texture(3)]],
                                constant DisplayParams &p [[buffer(0)]],
                                constant BlurParams &b [[buffer(1)]]) {
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    float2 size = float2(float(texY.get_width()), float(texY.get_height()));
    float3 ycc = fetchYCC(texY, texC, depth, in.uv, size, b);
    float y = ycc.x;
    float cb = ycc.y;
    float cr = ycc.z;
    float3 e;
    e.r = y + 1.4746 * cr;
    e.b = y + 1.8814 * cb;
    e.g = (y - 0.2627 * e.r - 0.0593 * e.b) / 0.6780;
    e = clamp(e, 0.0, 1.0);

    float3 sc = float3(hlgToScene(e.r), hlgToScene(e.g), hlgToScene(e.b)) * 3.77 * p.gain;
    float3 logv = e;
    if (p.profile != 3) {
        logv = float3(encode(sc.r, p.profile), encode(sc.g, p.profile), encode(sc.b, p.profile));
    }
    logv = clamp(logv, 0.0, 1.0);

    float3 outc;
    if (p.mode == 1) {
        outc = logv;
    } else if (p.mode == 2) {
        outc = viewTransform(sc);
    } else {
        float n = float(p.lutSize);
        float3 coord = (logv * (n - 1.0) + 0.5) / n;
        outc = lut.sample(s, coord).rgb;
    }
    return float4(clamp(outc, 0.0, 1.0), 1.0);
}
