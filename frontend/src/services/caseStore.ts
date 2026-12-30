import { AnalysisResult } from '../types/api';

/**
 * Keeps analyzed cases in this browser (IndexedDB). The server stores nothing.
 * If the browser blocks storage, cases last until the page is closed.
 */
const DB_NAME = 'dental-caries-cases';
const STORE = 'cases';
const MAX_CASES = 30;

const memory = new Map<string, AnalysisResult>();
let database: Promise<IDBDatabase | null> | undefined;

function open(): Promise<IDBDatabase | null> {
  database ??= new Promise((resolve) => {
    try {
      const request = indexedDB.open(DB_NAME, 1);
      request.onupgradeneeded = () => request.result.createObjectStore(STORE, { keyPath: 'id' });
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => resolve(null);
      request.onblocked = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
  return database;
}

async function run<T>(mode: IDBTransactionMode, action: (store: IDBObjectStore) => IDBRequest<T>): Promise<T | undefined> {
  const db = await open();
  if (!db) return undefined;
  return new Promise((resolve) => {
    try {
      const transaction = db.transaction(STORE, mode);
      const request = action(transaction.objectStore(STORE));
      transaction.oncomplete = () => resolve(request.result);
      transaction.onerror = () => resolve(undefined);
      transaction.onabort = () => resolve(undefined);
    } catch {
      resolve(undefined);
    }
  });
}

export const caseStore = {
  async save(analysis: AnalysisResult): Promise<void> {
    memory.set(analysis.id, analysis);
    await run('readwrite', (store) => store.put(analysis));
    for (const old of (await this.list()).slice(MAX_CASES)) {
      memory.delete(old.id);
      await run('readwrite', (store) => store.delete(old.id));
    }
  },

  async get(id: string): Promise<AnalysisResult | undefined> {
    return memory.get(id) ?? (await run<AnalysisResult>('readonly', (store) => store.get(id)));
  },

  /** Newest first. */
  async list(): Promise<AnalysisResult[]> {
    const saved = (await run<AnalysisResult[]>('readonly', (store) => store.getAll())) ?? [];
    const all = new Map([...saved.map((item) => [item.id, item] as const), ...memory]);
    return [...all.values()].sort((a, b) => b.timestamp.localeCompare(a.timestamp));
  },
};
