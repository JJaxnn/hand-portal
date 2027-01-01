#version 330
// Light paths around a Schwarzschild black hole. Lengths are in units of its
// radius, and for photons the bending reduces to a = -1.5 h^2 r / |r|^5.

uniform sampler2D scene;
uniform float aspect;
uniform vec2 center;
uniform float radius;
uniform float reach;
uniform float roll;
uniform float tilt;
uniform float phase;
uniform float brightness;
uniform float warp;
uniform int steps;
uniform vec3 hot;
uniform vec3 cold;

in vec2 uv;
out vec4 color;

const float DISK_IN = 2.5;
const float DISK_OUT = 8.2;

float hash(vec2 p) {
    vec3 q = fract(vec3(p.xyx) * 0.1031);
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}

// wraps in x after `period` cells so the disk has no seam
float ring_noise(vec2 p, float period) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float x0 = mod(i.x, period), x1 = mod(i.x + 1.0, period);
    return mix(mix(hash(vec2(x0, i.y)), hash(vec2(x1, i.y)), f.x),
               mix(hash(vec2(x0, i.y + 1.0)), hash(vec2(x1, i.y + 1.0)), f.x), f.y);
}

float gas(float r, float angle, float t) {
    float turn = (angle - t * 5.0 * pow(r, -1.5)) / 6.2831853;
    float n = 0.50 * ring_noise(vec2(turn * 9.0 + 9.0, r * 1.7), 9.0);
    n += 0.30 * ring_noise(vec2(turn * 23.0 + 23.0, r * 4.3 + 5.0), 23.0);
    n += 0.20 * ring_noise(vec2(turn * 41.0 + 41.0, r * 11.0 + 9.0), 41.0);
    return n;
}

vec3 heat(float t) {
    vec3 c = mix(cold * 0.25, cold, smoothstep(0.10, 0.38, t));
    c = mix(c, hot, smoothstep(0.34, 0.72, t));
    return mix(c, vec3(1.0, 0.97, 0.92), smoothstep(0.75, 1.5, t) * 0.8);
}

// gas at a point: rgb is the light it gives off, a is how much it blocks
vec4 disk(vec3 p, vec3 dir) {
    float r = length(p.xz);
    float x = (r - DISK_IN) / (DISK_OUT - DISK_IN);
    if (x <= 0.0 || x >= 1.0) return vec4(0.0);
    float height = 0.05 + 0.028 * r;
    float slab = exp(-p.y * p.y / (height * height));
    if (slab < 0.02) return vec4(0.0);

    // inner rings lap the outer ones and would wind up forever, so crossfade
    // between two copies that restart half a cycle apart
    const float CYCLE = 16.0;
    float angle = atan(p.z, p.x);
    float a = fract(phase / CYCLE), b = fract(phase / CYCLE + 0.5);
    float n = mix(gas(r, angle, a * CYCLE), gas(r, angle + 2.0, b * CYCLE), abs(2.0 * a - 1.0));

    float density = slab * smoothstep(0.0, 0.07, x) * pow(1.0 - x, 1.6);
    density *= 0.05 + 1.7 * smoothstep(0.34, 0.74, n);

    // the side turning towards us is brighter and hotter
    vec3 orbit = vec3(-p.z, 0.0, p.x) / r;
    float beta = 0.5 / sqrt(r - 1.0);
    float doppler = sqrt(1.0 - beta * beta) / (1.0 + beta * dot(orbit, dir));
    float temperature = pow(DISK_IN / r, 0.9) * doppler * (0.75 + 0.5 * n);
    return vec4(heat(temperature) * pow(doppler, 2.2) * (0.34 + 1.7 * temperature * temperature) * (0.5 + n), density);
}

vec4 trace(vec2 q, float jitter, mat3 to_disk) {
    float b2 = dot(q, q);
    vec3 pos = to_disk * vec3(q, -sqrt(max(reach * reach - b2, 0.0)));
    vec3 dir = to_disk * vec3(0.0, 0.0, 1.0);
    vec3 h = cross(pos, dir);
    float h2 = dot(h, h);

    vec3 light = vec3(0.0);
    float through = 1.0;
    bool captured = false;
    for (int i = 0; i < steps; i++) {
        float r2 = dot(pos, pos), r = sqrt(r2);
        if (r < 1.0) { captured = true; break; }
        if (r > reach + 0.01 && dot(pos, dir) > 0.0) break;
        float dt = clamp((r - 0.8) * 0.16, 0.05, 1.4);
        // small steps where there is gas to see
        if (r < DISK_OUT + 1.0) dt = min(dt, max(abs(pos.y) * 0.6, 20.0 / float(steps)));
        if (i == 0) dt *= jitter;
        dir += -1.5 * h2 * pos / (r2 * r2 * r) * dt;
        pos += dir * dt;
        vec4 d = disk(pos, normalize(dir));
        if (d.a > 0.0) {
            float a = 1.0 - exp(-d.a * dt * 4.2);
            light += through * a * d.rgb;
            through *= 1.0 - a;
            if (through < 0.02) break;
        }
    }
    if (dot(pos, pos) < 9.0) captured = true;

    vec3 behind = vec3(0.0);
    if (!captured && through >= 0.02) {
        vec3 o = transpose(to_disk) * pos;
        vec3 v = transpose(to_disk) * normalize(dir);
        vec2 hit = o.xy + v.xy * max(reach - o.z, 0.0) / max(v.z, 0.12);
        float b = sqrt(b2);
        // next to the shadow the offset runs off to infinity
        vec2 shift = (hit - q) * (1.0 - smoothstep(0.55, 1.0, b / reach));
        shift *= min(1.0, mix(3.0, 40.0, warp) / max(length(shift), 1e-3));
        vec2 s = q + shift * warp;
        float cr = cos(roll), sr = sin(roll);
        s = vec2(cr * s.x - sr * s.y, sr * s.x + cr * s.y);
        behind = texture(scene, (center + s * radius) / vec2(aspect, 1.0)).rgb;
        // the room gets darker close to the shadow and picks up some of the glow
        behind *= mix(0.25, 1.0, smoothstep(2.5, 6.0, b));
        behind *= mix(1.0, smoothstep(-0.1, 0.35, v.z), warp);
    }
    // film-like shoulder on the brightest channel, which keeps the hue
    light *= brightness * 0.95;
    float peak = max(light.r, max(light.g, light.b));
    light *= 1.3 * (1.0 - exp(-peak)) / max(peak, 1e-4);
    return vec4(light + behind * through, through);
}

void main() {
    vec2 p = uv * vec2(aspect, 1.0);
    vec2 q = (p - center) / radius;
    float cr = cos(roll), sr = sin(roll);
    q = vec2(cr * q.x + sr * q.y, -sr * q.x + cr * q.y);
    float b = length(q);
    if (b >= reach - 0.01) discard;

    float ct = cos(tilt), st = sin(tilt);
    mat3 to_disk = mat3(1.0, 0.0, 0.0, 0.0, ct, st, 0.0, -st, ct);
    float pixel = fwidth(p.y) / radius;
    float jitter = 0.3 + 0.7 * hash(gl_FragCoord.xy);

    // the rim is thinner than a pixel, one ray per pixel leaves it dashed
    vec4 sum = vec4(0.0);
    float clear = 0.0;
    int rays = b > 2.0 && b < 4.2 ? 4 : 1;
    for (int i = 0; i < rays; i++) {
        vec2 o = rays == 1 ? vec2(0.0) : vec2(i & 1, i >> 1) - 0.5 + vec2(0.13, -0.13) * float((i >> 1) * 2 - 1);
        vec4 c = trace(q + o * 0.5 * pixel, jitter, to_disk);
        // weigh bright samples down, otherwise a single one wins the pixel
        float w = 1.0 / (1.0 + max(c.r, max(c.g, c.b)));
        sum += vec4(c.rgb * w, w);
        clear += c.a / float(rays);
    }
    vec3 c = sum.rgb / sum.w;

    // light that circled the hole before it got out
    float ring = (b - 2.63) / max(0.03, pixel * 0.7);
    float side = 0.6 - 0.4 * q.x / b;
    c += hot * exp(-ring * ring) * clear * side * min(brightness, 2.0) * 0.55;
    color = vec4(c, 1.0);
}
