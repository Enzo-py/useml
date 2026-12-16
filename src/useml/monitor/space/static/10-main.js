"use strict";
// ── wiring ──────────────────────────────────────────────────────────────────
$("interval").value = following ? "live" : "paused";
$("interval").addEventListener("change", (event) => {
  following = event.target.value === "live"; prefs.set("live", following); renderLive();
  if (following) follow(); else stopFollowing();
});
$("refresh").addEventListener("click", () => tick(true));
$("search").addEventListener("input", (event) => { query = event.target.value; render(); });
$("drawerClose").addEventListener("click", closeDrawer);
$("backdrop").addEventListener("click", closeDrawer);
window.addEventListener("hashchange", readRoute);
document.addEventListener("visibilitychange", () => {
  renderLive();
  if (document.hidden) stopFollowing(); else follow();
});
document.addEventListener("keydown", (event) => {
  const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement?.tagName || "");
  if (event.key === "Escape" && route) closeDrawer();
  else if (!typing && (event.key === "r" || event.key === "R") && !event.metaKey && !event.ctrlKey) tick(true);
  else if (!typing && event.key === "/") { event.preventDefault(); $("search").focus(); }
});
start();
