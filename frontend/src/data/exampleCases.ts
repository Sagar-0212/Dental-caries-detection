import { AnalysisResult } from '../types/api';
import cases from './exampleCases.json';

/**
 * Real output of the hosted model for two public X-rays, saved so the dashboard
 * is not empty on a first visit. Sources (Wikimedia Commons):
 * EXAMPLE-01 "PAN TEETH.jpg" by Timpo, public domain.
 * EXAMPLE-02 "Pano-GH21101912.jpg" by Fastsmiles, CC0.
 */
export const EXAMPLE_CASES = cases as unknown as Record<string, AnalysisResult>;
