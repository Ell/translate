// Per-game cast editor (character → voice). The daemon writes these files
// while dubbing is on; here the user reviews and overrides them. Edits stay
// local until Save, which merges them into the file as it is on disk at
// that moment (the daemon may have cast new characters meanwhile) and
// writes it with cast::save. Editing sends nothing anywhere, so it works
// with dubbing off. Names stay in this window: never logged.

use crate::cast::{self, CastFile};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GameChoice {
    pub key: String,
    pub label: String,
}

impl std::fmt::Display for GameChoice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.label)
    }
}

#[derive(Debug, Clone)]
pub enum CastMsg {
    Select(GameChoice),
    Refresh,
    DisplayName(String),
    /// Game narrator voice id ("" = the Voice / Dub default).
    Narrator(String),
    /// Character, voice id. Picking a voice also locks it (manual).
    Voice(String, String),
    Manual(String, bool),
    Remove(String),
    /// Character, the one it's really the same person as: its name and
    /// other names become aliases of that one.
    MergeInto(String, String),
    /// An alias that's someone else after all: a character of its own
    /// again (cast anew when it next speaks).
    Unmerge(String),
    DeleteCast,
    ConfirmDelete(bool),
}

#[derive(Default)]
pub struct CastEditor {
    pub games: Vec<GameChoice>,
    pub selected: Option<String>,
    /// As loaded / last saved.
    pub original: CastFile,
    pub edited: CastFile,
    pub confirm_delete: bool,
    /// One-line feedback shown in the editor (not the footer).
    pub notice: Option<String>,
}

/// What Save needs to merge the edits into the on-disk file.
#[derive(Debug, Clone)]
pub struct CastSave {
    pub key: String,
    pub original: CastFile,
    pub edited: CastFile,
}

impl CastEditor {
    /// Reads the casts dir; keeps `prefer` selected when it still exists.
    pub fn load(prefer: Option<&str>) -> Self {
        let all = cast::list();
        let games: Vec<GameChoice> = all
            .iter()
            .map(|(key, file)| GameChoice { key: key.clone(), label: label(file) })
            .collect();
        let selected = prefer
            .filter(|k| all.iter().any(|(key, _)| key == k))
            .map(str::to_string)
            .or_else(|| all.first().map(|(k, _)| k.clone()));
        let file = selected
            .as_ref()
            .and_then(|k| all.iter().find(|(key, _)| key == k))
            .map(|(_, f)| f.clone())
            .unwrap_or_default();
        Self {
            games,
            selected,
            original: file.clone(),
            edited: file,
            confirm_delete: false,
            notice: None,
        }
    }

    pub fn is_dirty(&self) -> bool {
        self.selected.is_some() && !same(&self.original, &self.edited)
    }

    pub fn selected_choice(&self) -> Option<GameChoice> {
        let key = self.selected.as_ref()?;
        self.games.iter().find(|g| &g.key == key).cloned()
    }

    pub fn pending_save(&self) -> Option<CastSave> {
        if !self.is_dirty() {
            return None;
        }
        Some(CastSave {
            key: self.selected.clone()?,
            original: self.original.clone(),
            edited: self.edited.clone(),
        })
    }

    /// Characters removed but not saved yet.
    pub fn pending_removals(&self) -> usize {
        self.original
            .characters
            .keys()
            .filter(|k| !self.edited.characters.contains_key(*k) && !self.edited.aliases.contains_key(*k))
            .count()
    }

    /// After a successful save: `saved` is what's on disk now.
    pub fn saved(&mut self, key: &str, snapshot: &CastFile, saved: CastFile) {
        if self.selected.as_deref() != Some(key) {
            return;
        }
        // Edits made while the save was running stay pending.
        if same(&self.edited, snapshot) {
            self.edited = saved.clone();
        }
        if let Some(g) = self.games.iter_mut().find(|g| g.key == key) {
            g.label = label(&saved);
        }
        self.original = saved;
    }

    /// Returns true when the whole cast should be deleted now.
    pub fn update(&mut self, msg: CastMsg) -> bool {
        self.notice = None;
        match msg {
            CastMsg::Select(g) => {
                if self.selected.as_deref() == Some(g.key.as_str()) {
                    return false;
                }
                if self.is_dirty() {
                    self.notice = Some("Save or revert this game's changes before switching.".into());
                    return false;
                }
                *self = CastEditor::load(Some(&g.key));
            }
            CastMsg::Refresh => {
                if self.is_dirty() {
                    self.notice = Some("Save or revert your changes first.".into());
                    return false;
                }
                let keep = self.selected.clone();
                *self = CastEditor::load(keep.as_deref());
                self.notice = Some(format!(
                    "{} game{} found.",
                    self.games.len(),
                    if self.games.len() == 1 { "" } else { "s" }
                ));
            }
            CastMsg::DisplayName(s) => self.edited.display_name = s,
            CastMsg::Narrator(id) => self.edited.narrator_voice_id = id,
            CastMsg::Voice(name, id) => {
                if let Some(e) = self.edited.characters.get_mut(&name) {
                    e.voice_id = id;
                    e.manual = true;
                }
            }
            CastMsg::Manual(name, on) => {
                if let Some(e) = self.edited.characters.get_mut(&name) {
                    e.manual = on;
                }
            }
            CastMsg::Remove(name) => {
                self.edited.characters.remove(&name);
                self.edited.aliases.retain(|_, to| *to != name);
            }
            CastMsg::MergeInto(from, into) => {
                if cast::merge(&mut self.edited, &from, &into) {
                    self.notice = Some("Merged: they now share one voice. Save to keep it.".into());
                }
            }
            CastMsg::Unmerge(alias) => {
                if cast::unmerge(&mut self.edited, &alias) {
                    self.notice = Some("Split off: it gets its own voice when it next speaks.".into());
                }
            }
            CastMsg::DeleteCast => self.confirm_delete = self.selected.is_some(),
            CastMsg::ConfirmDelete(yes) => {
                self.confirm_delete = false;
                return yes && self.selected.is_some();
            }
        }
        false
    }
}

/// Picker label. cast::list fills display names in; never fall back to
/// the key (it's derived from the window class).
fn label(file: &CastFile) -> String {
    let n = file.characters.len();
    let name = if file.display_name.trim().is_empty() { "Unnamed game" } else { file.display_name.trim() };
    format!("{name}  ({n} character{})", if n == 1 { "" } else { "s" })
}

/// Structural equality (the cast types don't derive PartialEq).
fn same<T: serde::Serialize>(a: &T, b: &T) -> bool {
    serde_json::to_value(a).ok() == serde_json::to_value(b).ok()
}

/// Apply the edits (relative to `original`) to the file as it is on disk
/// now and write it. Characters and aliases the daemon added meanwhile
/// are kept, as are its line counters.
pub fn save_merged(job: &CastSave) -> anyhow::Result<CastFile> {
    let mut disk = cast::load(&job.key);
    let (orig, edit) = (&job.original, &job.edited);
    if edit.display_name != orig.display_name {
        disk.display_name = edit.display_name.trim().to_string();
    }
    if edit.narrator_voice_id != orig.narrator_voice_id {
        disk.narrator_voice_id = edit.narrator_voice_id.clone();
    }
    for (name, before) in &orig.characters {
        match edit.characters.get(name) {
            None => {
                disk.characters.remove(name);
            }
            Some(after) if !same(before, after) => {
                let mut e = after.clone();
                if let Some(d) = disk.characters.get(name) {
                    e.lines_seen = d.lines_seen;
                }
                disk.characters.insert(name.clone(), e);
            }
            Some(_) => {}
        }
    }
    // Split off in this window (Unmerge).
    for (name, after) in &edit.characters {
        if !orig.characters.contains_key(name) && !disk.characters.contains_key(name) {
            disk.aliases.remove(name);
            disk.characters.insert(name.clone(), after.clone());
        }
    }
    for (alias, before) in &orig.aliases {
        if edit.aliases.get(alias) != Some(before) && disk.aliases.get(alias) == Some(before) {
            disk.aliases.remove(alias);
        }
    }
    for (alias, to) in &edit.aliases {
        if orig.aliases.get(alias) != Some(to) && disk.characters.contains_key(to) {
            disk.characters.remove(alias);
            disk.aliases.insert(alias.clone(), to.clone());
        }
    }
    cast::save(&job.key, &disk)?;
    Ok(disk)
}

/// Remove a game's cast file (and the backup cast::load keeps of an
/// unreadable one). Errors carry no path or key: the key is derived from
/// the game's window class.
pub fn delete(key: &str) -> Result<(), String> {
    crate::cast::delete(key).map_err(|e| format!("Couldn't delete this cast: {}", e.kind()))
}
