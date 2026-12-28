import React from 'react';

interface HighlightTextProps {
  text: string;
  spans?: [number, number][];
  terms?: string[];
}

function findSpansByTerms(text: string, terms: string[]): [number, number][] {
  if (!text || !terms.length) return [];
  const lower = text.toLowerCase();
  const raw: [number, number][] = [];
  const sorted = [...new Set(terms.filter((t) => t.trim().length >= 2))].sort(
    (a, b) => b.length - a.length
  );
  for (const t of sorted) {
    const needle = t.toLowerCase();
    let idx = 0;
    let count = 0;
    while (count < 12) {
      const hit = lower.indexOf(needle, idx);
      if (hit === -1) break;
      raw.push([hit, hit + needle.length]);
      idx = hit + needle.length;
      count += 1;
    }
  }
  if (!raw.length) return [];
  raw.sort((a, b) => a[0] - b[0]);
  const merged: [number, number][] = [raw[0]];
  for (let i = 1; i < raw.length; i++) {
    const last = merged[merged.length - 1];
    if (raw[i][0] <= last[1]) {
      last[1] = Math.max(last[1], raw[i][1]);
    } else {
      merged.push(raw[i]);
    }
  }
  return merged;
}

export const HighlightText: React.FC<HighlightTextProps> = ({ text, spans, terms }) => {
  const effectiveSpans = spans && spans.length > 0 ? spans : findSpansByTerms(text, terms ?? []);
  if (!effectiveSpans.length) {
    return <>{text}</>;
  }

  const parts: React.ReactNode[] = [];
  let cursor = 0;
  effectiveSpans.forEach(([s, e], idx) => {
    const start = Math.max(cursor, Math.min(text.length, s));
    const end = Math.max(start, Math.min(text.length, e));
    if (start > cursor) {
      parts.push(<React.Fragment key={`t-${idx}`}>{text.slice(cursor, start)}</React.Fragment>);
    }
    if (end > start) {
      parts.push(
        <mark key={`m-${idx}`} className="hl-mark">
          {text.slice(start, end)}
        </mark>
      );
    }
    cursor = end;
  });
  if (cursor < text.length) {
    parts.push(<React.Fragment key="tail">{text.slice(cursor)}</React.Fragment>);
  }
  return <>{parts}</>;
};
