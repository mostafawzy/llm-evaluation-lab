import type { GraderSummary } from './api';

export function percent(rate: number | null | undefined): string {
  return rate == null ? '–' : `${Math.round(rate * 100)}%`;
}

export function passRate(grade: GraderSummary | undefined): string {
  if (!grade || grade.total === 0) return '–';
  const ci = grade.ci95 ? ` (95% CI ${percent(grade.ci95[0])}–${percent(grade.ci95[1])})` : '';
  return `${grade.passed}/${grade.total}${ci}`;
}

export function ms(value: number | null | undefined): string {
  if (value == null) return '–';
  return value >= 1000 ? `${(value / 1000).toFixed(2)} s` : `${Math.round(value)} ms`;
}

export function formatDate(iso: string): string {
  return new Date(iso).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' });
}
