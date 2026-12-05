// AudioWorklet: takes the mic stream at the device rate (usually 44.1/48 kHz),
// downsamples to 16 kHz mono, converts to Int16 PCM and posts ~100 ms chunks.
const TARGET_RATE = 16000;
const CHUNK_SAMPLES = 1600; // 100 ms at 16 kHz

class PcmDownsampler extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / TARGET_RATE;
    this.pos = 0; // fractional read position into the incoming stream
    this.prev = 0; // last sample of the previous block, for interpolation
    this.out = new Int16Array(CHUNK_SAMPLES);
    this.outLen = 0;
    this.sumSq = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0) return true;
    const ch = input[0];
    const n = ch.length;

    // Linear interpolation between samples; index -1 refers to the previous block's last sample.
    while (this.pos < n - 1) {
      const i = Math.floor(this.pos);
      const frac = this.pos - i;
      const a = i < 0 ? this.prev : ch[i];
      const b = ch[i + 1];
      let s = a + (b - a) * frac;
      s = Math.max(-1, Math.min(1, s));
      this.sumSq += s * s;
      this.out[this.outLen++] = s < 0 ? s * 0x8000 : s * 0x7fff;
      if (this.outLen === CHUNK_SAMPLES) {
        const level = Math.sqrt(this.sumSq / CHUNK_SAMPLES);
        const buf = this.out.buffer.slice(0);
        this.port.postMessage({ pcm: buf, level }, [buf]);
        this.outLen = 0;
        this.sumSq = 0;
      }
      this.pos += this.ratio;
    }
    this.pos -= n;
    this.prev = ch[n - 1];
    return true;
  }
}

registerProcessor("pcm-downsampler", PcmDownsampler);
