import type { Trace } from './types';

export async function load<T>(file: string): Promise<T> {
  const response = await fetch(`/data/${file}`);
  if (!response.ok) throw new Error(`Could not load ${file} (${response.status})`);
  return response.json();
}

const traces = new Map<string, Promise<Trace>>();

/** Fetch a trace once; a failed fetch can be retried. */
export function loadTrace(file: string): Promise<Trace> {
  let trace = traces.get(file);
  if (!trace) {
    trace = load<Trace>(file);
    trace.catch(() => traces.delete(file));
    traces.set(file, trace);
  }
  return trace;
}
