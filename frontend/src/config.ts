import { EXAMPLE_CASES } from './data/exampleCases';

/** Bundled cases: public-domain X-rays with saved output from the real model. */
export const isExampleCase = (id?: string): boolean => Boolean(id && id in EXAMPLE_CASES);

export const EXAMPLE_NOTICE =
  'Example case: a public-domain X-ray with real model output. Not for medical use.';

export const SAMPLE_XRAY_URL = '/samples/sample-1.jpg';
