/**
 * The CGRM engine (cgrm-rs) compiled to WebAssembly. There are no rules in JavaScript here.
 *
 * cgrm_engine.wasm is a build product of cgrm-rs, see worker/README.md.
 */
import engineModule from "./cgrm_engine.wasm";

const MAX_COMMAND_BYTES = 8192;
const MAX_RESULT_BYTES = 65536;

const failure = (code, error) => ({ ok: false, code, error: `${code}: ${error}` });

/** Start an empty engine. Make one for each request, so that visitors never share memory. */
export function createEngine() {
  const { exports: wasm } = new WebAssembly.Instance(engineModule);
  let stopped = false;

  const read = (length) =>
    new TextDecoder().decode(new Uint8Array(wasm.memory.buffer, wasm.cgrm_output(), length));

  const encode = (text) => new TextEncoder().encode(text);
  const write = (bytes) => {
    const start = wasm.cgrm_input(bytes.length); // can move wasm.memory.buffer, so it goes first
    new Uint8Array(wasm.memory.buffer, start, bytes.length).set(bytes);
  };

  return {
    /** Run one assert or eval command and return the engine's own result. */
    execute(command) {
      const input = encode(JSON.stringify(command));
      if (input.length > MAX_COMMAND_BYTES) return failure("ERR_LIMIT", "The command is too long.");
      if (stopped) return failure("ERR_LIMIT", "The engine stopped at an earlier command.");
      try {
        write(input);
        const length = wasm.cgrm_execute();
        if (length > MAX_RESULT_BYTES) return failure("ERR_LIMIT", "The result is too long.");
        const { latency_ms: _noClockInWasm, ...result } = JSON.parse(read(length));
        return result;
      } catch {
        // A trap (out of memory or stack) leaves the instance in an unknown state.
        stopped = true;
        return failure("ERR_LIMIT", "The calculation needs more memory than this server allows.");
      }
    },

    /** The engine's own instructions for a language model that has to answer this question. */
    guide(question) {
      write(encode(question));
      return JSON.parse(read(wasm.cgrm_guide()));
    },
  };
}
