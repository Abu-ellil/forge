//! Arabic shaping and rendering for the egui UI.
//!
//! egui 0.32 does not shape complex scripts, so Arabic text is shaped with
//! cosmic-text (HarfBuzz via rustybuzz) and uploaded as a texture. This gives
//! correct letter joining, diacritics and RTL layout instead of disconnected
//! glyphs.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use cosmic_text::{
    Align, Attrs, Buffer, Color, Family, FontSystem, Metrics, Shaping, SwashCache,
};
use eframe::egui;

/// True when the text contains Arabic (or Arabic Presentation Forms).
pub fn has_arabic(text: &str) -> bool {
    text.chars().any(|c| {
        matches!(c as u32,
            0x0600..=0x06FF | 0x0750..=0x077F | 0x08A0..=0x08FF | 0xFB50..=0xFDFF | 0xFE70..=0xFEFF)
    })
}

pub struct ArabicTextures {
    font_system: FontSystem,
    cache: SwashCache,
    textures: std::collections::HashMap<u64, (egui::TextureHandle, egui::Vec2)>,
    last_key: u64,
}

impl Default for ArabicTextures {
    fn default() -> Self {
        Self {
            font_system: FontSystem::new(),
            cache: SwashCache::new(),
            textures: std::collections::HashMap::new(),
            last_key: 0,
        }
    }
}

impl ArabicTextures {
    /// Shaped texture for `text`, wrapped to `max_width` pixels.
    /// Keyed by content + width + size so streaming reuses stable textures.
    pub fn texture(
        &mut self,
        ctx: &egui::Context,
        text: &str,
        max_width: u32,
        font_size: f32,
        color: egui::Color32,
    ) -> Option<(egui::TextureHandle, egui::Vec2)> {
        if !has_arabic(text) || text.trim().is_empty() {
            return None;
        }
        let mut hasher = DefaultHasher::new();
        text.hash(&mut hasher);
        max_width.hash(&mut hasher);
        (font_size as u32).hash(&mut hasher);
        (color.r(), color.g(), color.b(), color.a()).hash(&mut hasher);
        let key = hasher.finish();
        if let Some(hit) = self.textures.get(&key) {
            return Some(hit.clone());
        }

        let metrics = Metrics::new(font_size, font_size * 1.45);
        let mut buffer = Buffer::new(&mut self.font_system, metrics);
        buffer.set_size(Some(max_width as f32), None);
        let attrs = Attrs::new()
            .family(Family::Name("Arial"))
            .color(Color::rgba(color.r(), color.g(), color.b(), 255));
        buffer.set_text(text, &attrs, Shaping::Advanced, Some(Align::Left));
        buffer.shape_until_scroll(&mut self.font_system, false);

        let mut w = 0i32;
        let mut h = 0i32;
        for run in buffer.layout_runs() {
            w = w.max(run.line_w.ceil() as i32);
            h = h.max((run.line_y + metrics.line_height).ceil() as i32);
        }
        if w <= 0 || h <= 0 {
            return None;
        }
        let (w, h) = (w as usize + 4, h as usize + 4);
        let mut pixels = vec![0u8; w * h * 4];

        buffer.draw(
            &mut self.font_system,
            &mut self.cache,
            Color::rgba(color.r(), color.g(), color.b(), 255),
            |x, y, pw, ph, px| {
                let alpha = px.a() as f32 / 255.0;
                for dy in 0..ph as i32 {
                    for dx in 0..pw as i32 {
                        let xx = x + dx + 2;
                        let yy = y + dy + 2;
                        if xx < 0 || yy < 0 || xx as usize >= w || yy as usize >= h {
                            continue;
                        }
                        let idx = ((yy as usize * w) + xx as usize) * 4;
                        // source-over blend of a colored glyph onto transparent
                        let a = alpha;
                        let dst_a = pixels[idx + 3] as f32 / 255.0;
                        let out_a = a + dst_a * (1.0 - a);
                        if out_a <= 0.0 {
                            continue;
                        }
                        for c in 0..3 {
                            let src = [px.r(), px.g(), px.b()][c] as f32 / 255.0;
                            let dst = pixels[idx + c] as f32 / 255.0;
                            pixels[idx + c] =
                                ((src * a + dst * dst_a * (1.0 - a)) / out_a * 255.0) as u8;
                        }
                        pixels[idx + 3] = (out_a * 255.0) as u8;
                    }
                }
            },
        );

        let image = egui::ColorImage::from_rgba_unmultiplied([w, h], &pixels);
        let texture = ctx.load_texture(
            format!("arabic-{key:x}"),
            image,
            egui::TextureOptions::LINEAR,
        );
        let size = egui::vec2(w as f32, h as f32);
        self.last_key = key;
        self.textures.insert(key, (texture.clone(), size));

        // Bound the cache: streaming a long answer creates many textures.
        if self.textures.len() > 96 {
            let oldest = *self.textures.keys().min().unwrap_or(&self.last_key);
            self.textures.remove(&oldest);
        }
        Some((texture, size))
    }
}
