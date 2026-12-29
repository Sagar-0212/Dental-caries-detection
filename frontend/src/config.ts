/**
 * True only for the public portfolio build (VITE_PUBLIC_DEMO=true, set in vercel.json).
 * That build has no inference backend, so it must never present generated findings
 * as model output: uploads are disabled and sample cases are labelled as illustrative.
 */
export const IS_PUBLIC_DEMO = (import.meta as any).env?.VITE_PUBLIC_DEMO === 'true';

export const DEMO_SAMPLE_CASE_ID = 'CA-1788719555516';

export const DEMO_NOTICE =
  'Illustrative sample data. Not model output, not a patient record, and not for medical use.';
