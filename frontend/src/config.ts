import { SAMPLE_ANALYSES } from './data/mockData';

/**
 * True only for the public portfolio build (VITE_PUBLIC_DEMO=true, set in vercel.json).
 * That build has no inference backend, so uploads are disabled.
 */
export const IS_PUBLIC_DEMO = (import.meta as any).env?.VITE_PUBLIC_DEMO === 'true';

export const DEMO_SAMPLE_CASE_ID = 'CA-1788719555516';

/** Built-in cases are written by hand to show the interface. The model never produced them. */
export const isSampleCase = (id?: string): boolean => Boolean(id && id in SAMPLE_ANALYSES);

export const DEMO_NOTICE =
  'Illustrative sample data. Not model output, not a patient record, and not for medical use.';
