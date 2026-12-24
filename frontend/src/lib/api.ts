import type {
  CampaignPlanResponse,
  CreatorsListResponse,
  CreatorSpotlight,
  HealthStatusResponse,
  PlanGenerateRequest,
  PushbackRequest,
  PushbackResponse,
  TrendsListResponse,
  ValidationMetricsResponse,
} from "@/types/api";

const API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000"
).replace(/\/$/, "");

export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    cache: "no-store",
  });

  if (!response.ok) {
    let detail = `Request failed with status ${response.status}`;
    try {
      const payload = (await response.json()) as { detail?: string };
      if (payload.detail) {
        detail = payload.detail;
      }
    } catch {
      // Non-JSON error body
    }
    throw new ApiError(response.status, detail);
  }

  return (await response.json()) as T;
}

export async function fetchHealth(): Promise<HealthStatusResponse> {
  return requestJson<HealthStatusResponse>("/api/v1/health");
}

export async function generateCampaignPlan(
  payload: PlanGenerateRequest,
): Promise<CampaignPlanResponse> {
  return requestJson<CampaignPlanResponse>("/api/v1/plans/generate", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function sendPlanPushback(
  payload: PushbackRequest,
): Promise<PushbackResponse> {
  return requestJson<PushbackResponse>("/api/v1/plans/pushback", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function fetchCreatorsCatalog(params?: {
  niche?: string;
  audit_status?: string;
  search?: string;
  limit?: number;
}): Promise<CreatorsListResponse> {
  const qs = new URLSearchParams();
  if (params?.niche) qs.set("niche", params.niche);
  if (params?.audit_status) qs.set("audit_status", params.audit_status);
  if (params?.search) qs.set("search", params.search);
  if (params?.limit) qs.set("limit", String(params.limit));
  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  return requestJson<CreatorsListResponse>(`/api/v1/creators${suffix}`);
}

export async function fetchCreatorSpotlight(
  creatorQuery: string,
  planId?: string,
): Promise<CreatorSpotlight> {
  const qs = new URLSearchParams();
  if (planId) qs.set("plan_id", planId);
  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  return requestJson<CreatorSpotlight>(
    `/api/v1/creators/${encodeURIComponent(creatorQuery)}${suffix}`,
  );
}

export async function fetchTrendForecasts(
  niche?: string,
): Promise<TrendsListResponse> {
  const suffix = niche ? `?niche=${encodeURIComponent(niche)}` : "";
  return requestJson<TrendsListResponse>(`/api/v1/trends${suffix}`);
}

export async function fetchValidationSummary(): Promise<ValidationMetricsResponse> {
  return requestJson<ValidationMetricsResponse>("/api/v1/validation/summary");
}
