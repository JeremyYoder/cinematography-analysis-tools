## 2024-05-17 - Initial Learnings
**Learning:** Initializing palette journal.
**Action:** Ready to document critical UX insights.

## 2024-05-17 - Accessible Drag and Drop Zones
**Learning:** Custom interactive elements like a `div` used as a drag-and-drop zone acting like a button require additional accessibility features because they aren't semantic `<button>` elements. Specifically, they need a semantic `role="button"`, `tabindex="0"` for keyboard focus capability, `:focus-visible` styling for visual focus indicators, and `keydown` event listeners for 'Enter' and 'Space' to be fully accessible to keyboard and screen reader users. Also explicitly hiding purely decorative internal elements, such as icons using `aria-hidden="true"`, improves screen reader experience.
**Action:** Whenever implementing a custom interactive element that replaces native semantic HTML (like a custom file drop zone), I will ensure keyboard navigation and screen-reader accessibility are implemented through roles, tabindex, focus styles, and keydown listeners.
