const REPO = "10xVector/market-cockpit";
const WORKFLOW = "update-cockpit.yml";

async function dispatchWorkflow(env) {
  if (!env.GH_DISPATCH_TOKEN) {
    throw new Error("Missing GH_DISPATCH_TOKEN secret");
  }
  const res = await fetch(
    `https://api.github.com/repos/${REPO}/actions/workflows/${WORKFLOW}/dispatches`,
    {
      method: "POST",
      headers: {
        Authorization: `Bearer ${env.GH_DISPATCH_TOKEN}`,
        Accept: "application/vnd.github+json",
        "User-Agent": "market-cockpit-cron-worker",
        "X-GitHub-Api-Version": "2022-11-28",
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ ref: "main" }),
    },
  );
  if (!res.ok) {
    const body = await res.text();
    throw new Error(`GitHub dispatch failed (${res.status}): ${body}`);
  }
  return { ok: true, status: res.status };
}

export default {
  async scheduled(controller, env, ctx) {
    ctx.waitUntil(
      dispatchWorkflow(env)
        .then((r) => console.log(`[market-cockpit-cron] Dispatched ${WORKFLOW} at ${new Date().toISOString()} -> ${r.status}`))
        .catch((err) => console.error("[market-cockpit-cron] Dispatch error:", err)),
    );
  },

  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname === "/health") {
      return new Response(JSON.stringify({ ok: true, repo: REPO, workflow: WORKFLOW }), {
        headers: { "content-type": "application/json" },
      });
    }
    return new Response("market-cockpit-cron active", { status: 200 });
  },
};
