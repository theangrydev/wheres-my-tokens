# Changes

## 0.2.0

Expect different numbers from the same data: this version counts some things that 0.1.0 missed, and no longer counts
others twice.

### What you may have to change

- **`config.yaml` moved** from the top of the repository to `wheres_my_tokens/config.yaml`. If you edited it in a clone,
  put your changes in a file of your own and pass it with `--config my.yaml`.
- **`--config` adds to the shipped settings.** Your file only needs what you want to change. An entry for a model that
  is already listed replaces that entry.
- **A setting that doesn't exist, or a price that can't be right, is an error** that says where it is. Misspelt settings
  were ignored.
- **A `~` in `output_dir` is your home folder.** It used to make a folder with that name.
- **`--config` with a missing file, and `--profile` with a missing folder, are errors.** Both were ignored.
- **`--until` includes the day that it names**, and days are in your own time zone. They were UTC.
- The cache is built again on the first run.

### Fixed: the wrong numbers

- Claude Code writes a line for each part of a response, and only the last line was read. Tool uses and thinking on the
  other lines were missed, so the table of action types was wrong.
- A session that is resumed or forked copies its history to a new file. Those requests were counted again.
- Cache writes are priced by how long they are kept: 1.25 times the input price for 5 minutes, 2 times for an hour. Each
  model had one of the two prices for all of them.
- After a run on every profile, a run with `--profile` gave the numbers of all of them.
- `analyze` took any two limits within 5 minutes for one, even of two accounts. It also split one limit in two at
  midnight, or when some of its messages quoted a date and others didn't. It now uses the time zone in the message.
- A retry just after a 5-hour reset could be taken for a weekly limit.
- `analyze` compared the windows that hit a limit with every other one, even from before the first hit or after the last,
  when that limit may not have been in force. It now takes only those in between.
- An error about another limit, such as the size of an image or a server that was busy, was counted as a usage limit.
- The limit of one model, such as "You've reached your Fable 5 limit", wasn't recognised.
- A request with no time was counted as today's.

### Fixed: the reports

- `limits` could promise a combined saving of more than 100%. It now gives the most that each change could save, or its
  share of the budget, and doesn't add them up.
- Subagents' turns no longer count as later turns of the main conversation, and a fork goes on from where its history
  ends.
- In the chart of sessions, long sessions covered all the others. The largest bubble now has a fixed size, and the scales
  are logarithmic.
- The bars were 5 characters long at most, not 40, and showed dollars as if they were tokens.
- The charts and the daily trend left out days without usage. The model chart left out all but five models. It
  now names eight and adds up the others.
- `summary` said that longer sessions use exponentially more tokens. Twice as long is up to four times as many.
- A cost could be a cent apart on Python 3.10 or 3.11, which add decimals less exactly than later versions.

### Fixed: crashes and lost files

- **`clean` deleted the whole output folder**, with anything else that was in it. It now deletes only the charts and
  the cache.
- One broken line, or one character that isn't UTF-8, no longer costs the whole file.
- Null token counts, usage that costs nothing, and an API key login no longer crash the reports.
- Two profiles whose folders have the same name are kept apart.
- On Windows, a report sent to a file no longer stops at a character that the file's encoding lacks, and the time zones
  in limit messages are known.

### New

- `limits` shows the tokens that each project wrote to the cache.
- Only the files that changed are read again, so most runs are quicker.
- `examples/make_sample.py` writes a made-up profile to try the reports on.

## 0.1.0

The first version.
