// One channel per group. XOR keeps columns from hitting the same memory bank.
// The calling shader defines N, LOG_N, THREADS and Twiddle.
StructuredBuffer<float> Xptr;
RWStructuredBuffer<float> Optr;
groupshared float2 Spectrum[N*N];

uint Address(uint y, uint x) { return y * N + (x ^ y); }

void Transform(uint lane, uint channel, bool inverse) {
    const uint frequency = N/2 + 1;
    for (uint i = lane; i < N*N; i += THREADS) {
        uint y = i/N, x = i%N;
        float2 v;
        if (inverse) {
            uint sx = x <= N/2 ? x : N-x, sy = x <= N/2 ? y : (N-y)%N;
            uint p = (channel*2*N + sy)*frequency + sx;
            v = float2(Xptr[p], Xptr[p + N*frequency]);
            if (x > N/2) v.y = -v.y;
        } else {
            v = float2(Xptr[channel*N*N + i], 0);
        }
        Spectrum[Address(reversebits(y) >> (32-LOG_N), reversebits(x) >> (32-LOG_N))] = v;
    }
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint axis = 0; axis < 2; axis++) {
        [unroll] for (uint stage = 0; stage < LOG_N; stage++) {
            uint halfSize = 1u << stage;
            for (uint pair = lane; pair < N*N/2; pair += THREADS) {
                uint outer = pair/(N/2), j = pair%(N/2), q = j & (halfSize-1);
                uint a = (j/halfSize)*(2*halfSize) + q, b = a + halfSize;
                uint pa = axis == 0 ? Address(outer,a) : Address(a,outer);
                uint pb = axis == 0 ? Address(outer,b) : Address(b,outer);
                float2 w = Twiddle[q*(32/halfSize)];
                if (inverse) w.y = -w.y;
                float2 u = Spectrum[pa], v = Spectrum[pb];
                float2 product = float2(w.x*v.x - w.y*v.y, w.x*v.y + w.y*v.x);
                Spectrum[pa] = u + product;
                Spectrum[pb] = u - product;
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }
    for (uint dst = lane; dst < N*N; dst += THREADS) {
        uint y = dst/N, x = dst%N;
        float2 v = Spectrum[Address(y,x)] / N;
        if (inverse) Optr[channel*N*N + dst] = v.x;
        else if (x < frequency) {
            uint p = (channel*2*N + y)*frequency + x;
            Optr[p] = v.x;
            Optr[p + N*frequency] = v.y;
        }
    }
}
