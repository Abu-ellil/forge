//! Modern dark theme and typography for the Forge desktop UI.

use eframe::egui::{self, FontData, FontDefinitions, FontFamily};

pub const BG: egui::Color32 = egui::Color32::from_rgb(11, 14, 20);
pub const PANEL: egui::Color32 = egui::Color32::from_rgb(17, 22, 31);
pub const SURFACE: egui::Color32 = egui::Color32::from_rgb(24, 31, 43);
pub const SURFACE_HOVER: egui::Color32 = egui::Color32::from_rgb(32, 41, 56);
pub const BORDER: egui::Color32 = egui::Color32::from_rgb(39, 49, 66);
pub const TEXT: egui::Color32 = egui::Color32::from_rgb(230, 237, 247);
pub const MUTED: egui::Color32 = egui::Color32::from_rgb(139, 152, 173);
pub const ACCENT: egui::Color32 = egui::Color32::from_rgb(77, 216, 192);
pub const ACCENT_SOFT: egui::Color32 = egui::Color32::from_rgb(32, 92, 84);
pub const PURPLE: egui::Color32 = egui::Color32::from_rgb(139, 124, 246);
pub const DANGER: egui::Color32 = egui::Color32::from_rgb(255, 123, 123);

/// Install a system UI font when available (Segoe UI on Windows), else keep
/// egui's default. Call once before creating the app.
pub fn install_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    let candidates = [
        ("C:/Windows/Fonts/segoeui.ttf", "Segoe UI"),
        ("C:/Windows/Fonts/segoeuib.ttf", "Segoe UI Bold"),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "DejaVu Sans"),
    ];
    let mut added = false;
    for (path, label) in candidates {
        if let Ok(bytes) = std::fs::read(path) {
            fonts
                .font_data
                .insert(label.to_string(), FontData::from_owned(bytes).into());
            fonts
                .families
                .get_mut(&FontFamily::Proportional)
                .unwrap()
                .insert(0, label.to_string());
            added = true;
            break;
        }
    }
    if added {
        ctx.set_fonts(fonts);
    }
}

/// Apply palette, widget styling and spacing.
pub fn apply(ctx: &egui::Context) {
    let mut v = egui::Visuals::dark();
    v.dark_mode = true;
    v.window_fill = BG;
    v.panel_fill = PANEL;
    v.extreme_bg_color = SURFACE;
    v.faint_bg_color = SURFACE;
    v.override_text_color = Some(TEXT);
    v.selection = egui::style::Selection {
        bg_fill: ACCENT_SOFT,
        stroke: egui::Stroke::new(1.0_f32, ACCENT),
    };
    v.hyperlink_color = ACCENT;
    v.error_fg_color = DANGER;
    v.warn_fg_color = egui::Color32::from_rgb(240, 185, 80);
    v.widgets.noninteractive.bg_fill = SURFACE;
    v.widgets.noninteractive.bg_stroke = egui::Stroke::new(1.0_f32, BORDER);
    v.widgets.noninteractive.fg_stroke.color = MUTED;
    v.widgets.inactive.bg_fill = SURFACE;
    v.widgets.inactive.bg_stroke = egui::Stroke::new(1.0_f32, BORDER);
    v.widgets.inactive.fg_stroke.color = TEXT;
    v.widgets.hovered.bg_fill = SURFACE_HOVER;
    v.widgets.hovered.bg_stroke = egui::Stroke::new(1.0_f32, ACCENT);
    v.widgets.hovered.fg_stroke.color = TEXT;
    v.widgets.active.bg_fill = ACCENT_SOFT;
    v.widgets.active.bg_stroke = egui::Stroke::new(1.5_f32, ACCENT);
    v.widgets.active.fg_stroke.color = TEXT;
    v.widgets.open.bg_fill = SURFACE_HOVER;
    v.widgets.open.bg_stroke = egui::Stroke::new(1.0_f32, PURPLE);
    v.widgets.open.fg_stroke.color = TEXT;
    for w in [
        &mut v.widgets.noninteractive,
        &mut v.widgets.inactive,
        &mut v.widgets.hovered,
        &mut v.widgets.active,
        &mut v.widgets.open,
    ] {
        w.corner_radius = egui::CornerRadius::same(9);
    }
    v.window_corner_radius = egui::CornerRadius::same(14);
    v.menu_corner_radius = egui::CornerRadius::same(10);
    ctx.set_visuals(v);

    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = egui::vec2(8.0, 7.0);
    style.spacing.button_padding = egui::vec2(11.0, 6.0);
    style.spacing.interact_size = egui::vec2(38.0, 26.0);
    style.text_styles.insert(
        egui::TextStyle::Heading,
        egui::FontId::new(19.0, FontFamily::Proportional),
    );
    style.text_styles.insert(
        egui::TextStyle::Body,
        egui::FontId::new(14.0, FontFamily::Proportional),
    );
    style.text_styles.insert(
        egui::TextStyle::Button,
        egui::FontId::new(13.5, FontFamily::Proportional),
    );
    style.text_styles.insert(
        egui::TextStyle::Small,
        egui::FontId::new(11.5, FontFamily::Proportional),
    );
    ctx.set_style(style);
}

/// A thin colored status dot followed by muted text.
pub fn status_pill(ui: &mut egui::Ui, color: egui::Color32, text: &str) {
    ui.horizontal(|ui| {
        ui.add(egui::Label::new(
            egui::RichText::new("●").color(color).size(11.0),
        ));
        ui.add(egui::Label::new(egui::RichText::new(text).small().color(MUTED)));
    });
}

/// Section caption used in the sidebar.
pub fn section(ui: &mut egui::Ui, label: &str) {
    ui.add_space(4.0);
    ui.add(egui::Label::new(
        egui::RichText::new(label.to_uppercase())
            .small()
            .strong()
            .color(MUTED),
    ));
    ui.add_space(2.0);
}
