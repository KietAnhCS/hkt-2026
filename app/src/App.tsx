// Main app: holds state, calls the backend, composes the UI panels.
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { save as saveDialog } from "@tauri-apps/plugin-dialog";
import { api, streamJob } from "./api";
import { buildShapes } from "./geometry";
import type { CheckResult, Instance, InstanceInfo, Output } from "./types";
import LayoutCanvas, { type LayoutCanvasHandle } from "./components/LayoutCanvas";
import { InputPanel, OutputPanel, SolvePanel, StatsBar } from "./components/Panels";

const IN_TAURI = "__TAURI_INTERNALS__" in window;
const EMPTY: Output = { placements: [] };
const HINT = "Drag to pan · scroll to zoom · click a piece to select its whole set";

/** Open a JSON file picker and read its contents. */
function pickJson<T>(): Promise<T | null> {
  return new Promise((resolve, reject) => {
    const el = document.createElement("input");
    el.type = "file"; el.accept = ".json";
    el.onchange = () => {
      const f = el.files?.[0];
      if (!f) return resolve(null);
      f.text().then((t) => resolve(JSON.parse(t) as T)).catch(reject);
    };
    el.click();
  });
}

const errMsg = (e: unknown) => (e instanceof Error ? e.message : String(e));

export default function App() {
  const [ready, setReady] = useState<"wait" | "ok" | "fail">("wait");
  const [timeLimit, setTimeLimit] = useState(100);

  const [idx, setIdx] = useState(0);
  const [inst, setInst] = useState<Instance | null>(null);
  const [info, setInfo] = useState<InstanceInfo | null>(null);
  const [output, setOutput] = useState<Output>(EMPTY);
  const [result, setResult] = useState<CheckResult | null>(null);
  const [time, setTime] = useState<number | null>(null);
  const [nText, setNText] = useState("–");

  const [job, setJob] = useState<string | null>(null);
  const [done, setDone] = useState(false);
  const [log, setLog] = useState<string[]>([]);
  const [status, setStatus] = useState(HINT);

  const [selectedSet, setSelectedSet] = useState(0);
  const [showSets, setShowSets] = useState(Infinity);
  const [colorBySet, setColorBySet] = useState(false);
  const [grid, setGrid] = useState(true);
  const canvas = useRef<LayoutCanvasHandle>(null);
  const closeStream = useRef<(() => void) | null>(null);

  const shapes = useMemo(() => (inst ? buildShapes(inst, output) : []), [inst, output]);
  const maxSet = useMemo(() => shapes.reduce((m, s) => Math.max(m, s.set), 0), [shapes]);
  const playValue = Math.min(showSets, maxSet);

  const addLog = useCallback((m: string) => setLog((l) => (l.length > 600 ? l.slice(-400) : l).concat(m)), []);
  const fail = useCallback((title: string, e: unknown) => {
    const m = errMsg(e);
    setStatus(`${title}${m ? ": " + m : ""}`); addLog(`!! ${title}${m ? ": " + m : ""}`);
  }, [addLog]);

  const showOutput = useCallback((out: Output) => {
    setOutput(out); setShowSets(Infinity); setSelectedSet(0);
  }, []);

  const resetRun = () => { setResult(null); setTime(null); setDone(false); };

  const setInstance = useCallback((i: Instance, inf: InstanceInfo) => {
    setInst(i); setInfo(inf); showOutput(EMPTY); setResult(null); setTime(null); setDone(false);
    setNText(`– / ${inf.n_max}`);
  }, [showOutput]);

  // ---------------------------------------------------------------- input
  const loadIndex = useCallback(async (i: number) => {
    try {
      const r = await api.test(i);
      setIdx(i); setInstance(r.instance, r.info); setStatus(`Loaded instance ${i}`);
    } catch (e) { fail("Failed to load instance", e); }
  }, [setInstance, fail]);

  const openInput = useCallback(async () => {
    try {
      const i = await pickJson<Instance>();
      if (!i) return;
      setInstance(i, await api.info(i)); setStatus("Opened input file");
    } catch (e) { fail("Invalid input file", e); }
  }, [setInstance, fail]);

  // ---------------------------------------------------------------- solve
  const solve = useCallback(async () => {
    if (!inst || job) return;
    resetRun(); setLog([]); showOutput(EMPTY);
    try {
      const { job_id } = await api.solve(inst, timeLimit);
      setJob(job_id);
      closeStream.current = streamJob(job_id, (ev) => {
        switch (ev.type) {
          case "log": addLog(ev.msg); break;
          case "progress": setOutput(ev.output); setShowSets(Infinity); setNText(`${ev.n} … optimizing`); break;
          case "done":
            setJob(null); setDone(true); setOutput(ev.output); setShowSets(Infinity);
            setResult(ev.result); setTime(ev.time); setNText(`${ev.result.n} / ${ev.result.n_max}`);
            setStatus(`Strategy: ${ev.why}`); break;
          case "error": setJob(null); fail("Error while solving", ev.msg); break;
        }
      }, () => { setJob(null); fail("Lost connection to backend", ""); });
    } catch (e) { fail("Could not solve", e); }
  }, [inst, job, timeLimit, addLog, fail, showOutput]);

  const stop = useCallback(async () => {
    if (!job) return;
    await api.stop(job);
    setStatus("Stopping… (finishing the current piece, keeping the best solution)");
  }, [job]);

  // ---------------------------------------------------------------- output
  const saveOutput = useCallback(async () => {
    if (!output.placements.length) return setStatus("No output yet: solve first");
    try {
      if (IN_TAURI) {
        const path = await saveDialog({ defaultPath: "output.json", filters: [{ name: "JSON", extensions: ["json"] }] });
        if (!path) return;
        await api.save(path, output); setStatus(`Saved ${path}`);
      } else {
        const a = document.createElement("a");
        a.href = URL.createObjectURL(new Blob([JSON.stringify(output)], { type: "application/json" }));
        a.download = "output.json"; a.click(); setStatus("Downloaded output.json");
      }
    } catch (e) { fail("Could not save", e); }
  }, [output, fail]);

  const checkOutput = useCallback(async () => {
    if (!inst) return;
    try {
      const out = await pickJson<Output>();
      if (!out) return;
      const r = await api.check(inst, out);
      showOutput(out); setResult(r); setTime(null); setNText(`${r.n} / ${r.n_max}`); setStatus("Output checked");
    } catch (e) { fail("Could not check", e); }
  }, [inst, fail, showOutput]);

  // ---------------------------------------------------------------- startup + shortcuts
  useEffect(() => {
    let alive = true;
    (async () => {
      for (let i = 0; i < 120 && alive; i++) {
        try {
          await api.health();
          setReady("ok"); loadIndex(0); return;
        } catch { await new Promise((r) => setTimeout(r, 500)); }
      }
      if (alive) setReady("fail");
    })();
    return () => { alive = false; closeStream.current?.(); };
  }, [loadIndex]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!e.ctrlKey) return;
      if (e.key === "o") { e.preventDefault(); openInput(); }
      else if (e.key === "s") { e.preventDefault(); saveOutput(); }
      else if (e.key === "Enter") { e.preventDefault(); solve(); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [openInput, saveOutput, solve]);

  return (
    <>
      {ready !== "ok" && (
        <div className="boot">
          {ready === "wait" ? "Starting backend…"
            : "Cannot connect to backend (http://127.0.0.1:8765). Please run run_backend.bat."}
        </div>
      )}
      <StatsBar nText={nText} result={result} time={time} />
      <main>
        <aside className="left">
          <InputPanel idx={idx} setIdx={setIdx} info={info} onLoad={loadIndex} onOpen={openInput} />
          <SolvePanel timeLimit={timeLimit} setTimeLimit={setTimeLimit} running={job !== null} done={done}
            log={log} onSolve={solve} onStop={stop} />
        </aside>
        <section className="centre">
          <div className="toolbar">
            <label><input type="checkbox" checked={colorBySet} onChange={(e) => setColorBySet(e.target.checked)} /> Color by set</label>
            <label><input type="checkbox" checked={grid} onChange={(e) => setGrid(e.target.checked)} /> 500 mm grid</label>
            <button onClick={() => canvas.current?.fit()}>⤢ Fit view</button>
            <span className="sep" />
            Show up to set:
            <input type="range" min={0} max={maxSet} value={playValue} onChange={(e) => setShowSets(+e.target.value)} />
            <span>{maxSet ? `${playValue} / ${maxSet}` : "–"}</span>
          </div>
          <LayoutCanvas ref={canvas} inst={inst} shapes={shapes} showSets={showSets} selectedSet={selectedSet}
            colorBySet={colorBySet} grid={grid} onPick={setSelectedSet} />
          <footer className="status">{status}</footer>
        </section>
        <aside className="right">
          <OutputPanel maxSet={maxSet} selectedSet={selectedSet} onSelect={setSelectedSet}
            errors={result?.errors ?? []} onSave={saveOutput} onCheck={checkOutput} />
        </aside>
      </main>
    </>
  );
}
