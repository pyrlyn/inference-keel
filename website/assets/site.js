(() => {
  const root = document.documentElement;
  const key = "pyrlyn-theme";
  const saved = localStorage.getItem(key);
  if (saved === "light" || saved === "dark") root.dataset.mode = saved;

  const toggle = document.querySelector("[data-theme-toggle]");
  if (toggle) {
    toggle.addEventListener("click", () => {
      const next = root.dataset.mode === "light" ? "dark" : "light";
      root.dataset.mode = next;
      localStorage.setItem(key, next);
      toggle.setAttribute("aria-pressed", String(next === "light"));
    });
  }

  document.querySelectorAll("[data-copy]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const text = btn.getAttribute("data-copy") || "";
      try {
        await navigator.clipboard.writeText(text);
        const orig = btn.textContent;
        btn.textContent = "Copied";
        setTimeout(() => { btn.textContent = orig; }, 1400);
      } catch {}
    });
  });

  const filterInput = document.querySelector("[data-nav-filter]");
  if (filterInput) {
    const items = Array.from(document.querySelectorAll("[data-nav-item]"));
    filterInput.addEventListener("input", () => {
      const q = filterInput.value.trim().toLowerCase();
      for (const el of items) {
        const hay = (el.getAttribute("data-nav-item") || "").toLowerCase();
        el.hidden = Boolean(q && !hay.includes(q));
      }
    });
    document.addEventListener("keydown", (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        filterInput.focus();
      }
    });
  }
})();
