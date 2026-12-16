# Labelling guide: the human test set

These 500 comments are the test set for every model in the project. Every number in the README comes from them, so careful labels matter more than fast ones.

## What to do

1. Open `data/human_test/to_label.csv` (see [Opening the file](#opening-the-file) so the text isn't changed).
2. Read each comment and type one label in the `label` column: `negative`, `neutral` or `positive`.
3. Don't change the `id` or `text` columns, and don't sort or delete rows.
4. Save it as **`data/human_test/labels.csv`** (CSV UTF-8), next to the original.
5. Check it:

   ```bash
   python -m scripts.check_labels
   ```

   It lists any missing or invalid labels by `id`. Fix those and run it again until it reports no problems.

You can stop and come back: save `labels.csv` with some labels empty, and the check tells you how many are left.

Short forms also work: `neg`, `neu`, `pos`, or `-1`, `0`, `1`.

## The rules

1. **Label the feeling in the comment, not whether the person liked the video.**
2. **Questions and requests are neutral**, unless they clearly praise or complain.
3. **For sarcasm, label what the person means.**
4. **For mixed opinions, choose the stronger feeling**, or neutral if they're balanced.
5. **For emoji only, use the usual meaning.**
6. **Sad but supportive comments are positive.**

## Examples

| Comment | Label | Why |
|---|---|---|
| This tutorial saved my exam, thank you! | positive | Clear praise |
| What camera do you use? | neutral | A question (rule 2) |
| Can you make one about Docker next? | neutral | A request (rule 2) |
| Can you PLEASE fix your audio, it's unbearable | negative | A request that clearly complains (rule 2) |
| Oh great, another 20-minute intro. Love that. | negative | Sarcasm: they mean the opposite (rule 3) |
| Great editing but the content was wrong in places | negative | Mixed, and the complaint is stronger (rule 4) |
| Good points, some I disagree with | neutral | Mixed and balanced (rule 4) |
| 😂😂😂 | positive | Laughing usually means enjoyment (rule 5) |
| 😡 | negative | Usual meaning of the emoji (rule 5) |
| Rest in peace, legend. You'll be missed ❤️ | positive | Sad but supportive (rule 6) |
| This war footage is horrifying | negative | The feeling is negative, even if they liked the video (rule 1) |
| @user at 3:45 | neutral | No feeling expressed |

Usernames appear as `@user` and links as `http`. That's how the model sees them.

Some comments aren't in English, or are hard to read. Give them your best guess using the same rules; don't leave them empty.

## Opening the file

Spreadsheet programs can change text that starts with `=`, `+`, `-` or `@` into formulas. To avoid this:

- **Excel:** don't double-click the file. Use **Data → From Text/CSV**, choose the file, set **File Origin** to **65001: Unicode (UTF-8)**, then **Load**. Save with **File → Save As → CSV UTF-8 (Comma delimited)**.
- **Google Sheets:** **File → Import → Upload**, and untick **Convert text to numbers, dates, and formulas**. Download with **File → Download → Comma-separated values**, then rename the file to `labels.csv`.
- **LibreOffice Calc:** in the import window choose **UTF-8**, and set the `text` column type to **Text**.

The check only uses the `id` and `label` columns, so a changed `text` cell won't break anything, but it does warn you about it.

## Things to avoid

- Don't look up the comment's dataset label or video. The point is an independent label.
- Don't label in long sessions. 100 at a time keeps the labels consistent.
- If you change your mind about how a rule applies, note it, and recheck the comments you already labelled that way.
