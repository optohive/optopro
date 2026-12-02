// The page stays where the user scrolled it. While the app reruns,
// Streamlit replaces the page's parts one by one, and the page is for a moment shorter: the view
// would jump up. So the page keeps its height while a run goes on, and lets go when it ends.
// Mounted once per page (look.skeleton).
export default function () {
  const app = document.querySelector("[data-testid=stApp]");
  const page = document.querySelector("[data-testid=stMain] > *");
  if (!app || !page || app.__kept) return;
  app.__kept = true;
  new MutationObserver(() => {
    // held while a run goes on, also while a click asks for the next one (rerunRequested)
    const running = app.getAttribute("data-test-script-state") !== "notRunning";
    page.style.minHeight = running ? `${page.scrollHeight}px` : "";
  }).observe(app, { attributes: true, attributeFilter: ["data-test-script-state"] });
}
