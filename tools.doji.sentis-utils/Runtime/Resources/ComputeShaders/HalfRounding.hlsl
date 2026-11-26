#ifndef DOJI_HALF_ROUNDING
#define DOJI_HALF_ROUNDING

// The float16 bits of f, rounded to the nearest float16 with ties to even, as torch's .half() rounds. f32tof16
// can round toward zero instead: on an NVIDIA GPU with D3D, it gave a value one float16 step below the nearest. So
// this takes the f32tof16 result and the next float16 away from zero, and keeps the nearer one.
uint F32ToF16Nearest(float f)
{
    uint h = f32tof16(f);
    // Infinity and NaN stay.
    if ((h & 0x7c00) == 0x7c00)
        return h;
    float low = f16tof32(h);
    float high = f16tof32(h + 1);
    float dLow = abs(f - low);
    float dHigh = abs(high - f);
    return dHigh < dLow || dHigh == dLow && (h & 1) ? h + 1 : h;
}

#endif
