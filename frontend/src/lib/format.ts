const INR_FORMATTER = new Intl.NumberFormat("en-IN", {
  maximumFractionDigits: 0,
});

export const NICHE_LABELS: Record<string, string> = {
  skincare_beauty: "Skincare & Beauty",
  tech_gadgets: "Tech & Gadgets",
  fitness_nutrition: "Fitness & Nutrition",
  personal_finance: "Personal Finance",
  food_lifestyle: "Food & Lifestyle",
  college_productivity: "College & Productivity",
  all_niches_multi_category: "All Niches (Multi-Category)",
};

export function formatInr(amount: number): string {
  const sign = amount < 0 ? "-" : "";
  return `${sign}₹${INR_FORMATTER.format(Math.abs(Math.round(amount)))}`;
}

export function formatSignedInr(amount: number): string {
  const prefix = amount > 0 ? "+" : amount < 0 ? "-" : "";
  return `${prefix}₹${INR_FORMATTER.format(Math.abs(Math.round(amount)))}`;
}

export function formatInrCompact(amount: number): string {
  const abs = Math.abs(amount);
  const sign = amount < 0 ? "-" : "";
  if (abs >= 10_000_000) {
    return `${sign}₹${(abs / 10_000_000).toFixed(2)}Cr`;
  }
  if (abs >= 100_000) {
    return `${sign}₹${(abs / 100_000).toFixed(2).replace(/\.00$/, "")}L`;
  }
  if (abs >= 1_000) {
    return `${sign}₹${(abs / 1_000).toFixed(1).replace(/\.0$/, "")}K`;
  }
  return `${sign}₹${Math.round(abs)}`;
}

export function formatViewsCompact(views: number): string {
  const abs = Math.abs(views);
  const sign = views < 0 ? "-" : "";
  if (abs >= 1_000_000) {
    return `${sign}${(abs / 1_000_000).toFixed(2).replace(/\.00$/, "")}M`;
  }
  if (abs >= 1_000) {
    return `${sign}${(abs / 1_000).toFixed(1).replace(/\.0$/, "")}K`;
  }
  return `${sign}${Math.round(abs)}`;
}

export function formatSignedViewsCompact(views: number): string {
  const prefix = views > 0 ? "+" : "";
  return `${prefix}${formatViewsCompact(views)}`;
}

export function formatSignedPercent(value: number): string {
  const prefix = value > 0 ? "+" : "";
  return `${prefix}${value.toFixed(1)}%`;
}

export function formatNiche(niche: string): string {
  return NICHE_LABELS[niche] ?? niche.replaceAll("_", " ");
}
