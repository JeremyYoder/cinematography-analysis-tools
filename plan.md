1. **Explore & Read Files**: Review `web/index.html`, `web/app.js`, and `web/style.css` to understand how the drop zone is implemented.
2. **Update index.html**: Use `replace_with_git_merge_diff` to add `role="button"`, `tabindex="0"`, `aria-label` to the drop zone, and `aria-hidden="true"` to the decorative icon and loader.
3. **Verify index.html**: Use `cat web/index.html` to confirm the HTML attributes were applied correctly.
4. **Update app.js**: Use `replace_with_git_merge_diff` to add a `keydown` listener for 'Enter' and 'Space' keys to trigger the file input.
5. **Verify app.js**: Use `cat web/app.js` to ensure the event listener was properly added.
6. **Update style.css**: Use `replace_with_git_merge_diff` to add a `:focus-visible` outline to `.upload-card` to ensure keyboard focus is visible.
7. **Verify style.css**: Use `cat web/style.css` to check the CSS modifications.
8. **Test the changes**: Run unit tests with `PYTHONPATH=".:src" python3 -m unittest discover -p 'test_*.py'` to ensure no regressions.
9. **Visual Verification**: Follow frontend verification instructions (start a server, write a Playwright script, capture screenshots/videos, call `frontend_verification_complete`).
10. **Log Learning**: Append the learning about accessible div-based buttons to `.jules/palette.md` using `cat << 'EOF' >>`.
11. **Verify Log**: Use `cat .jules/palette.md` to ensure the journal entry was properly recorded.
12. **Complete pre-commit steps**: Complete pre-commit steps to ensure proper testing, verification, review, and reflection are done.
13. **Submit Change**: Use `submit` to create a PR with the required format.
