//! Forge desktop UI (egui/eframe) — modern dark chat layout.

mod arabic;
mod theme;
mod worker;

use arabic::{has_arabic, ArabicTextures};
use std::sync::mpsc::TryRecvError;

use eframe::egui::{self, RichText};
use theme::*;
use worker::{Backend, Command, Event, Worker};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Lang {
    En,
    Ar,
}

fn tr(lang: Lang, en: &'static str, ar: &'static str) -> &'static str {
    match lang {
        Lang::En => en,
        Lang::Ar => ar,
    }
}

#[derive(Clone, Default)]
struct Message {
    role: String,
    text: String,
}

struct ForgeApp {
    worker: Worker,
    messages: Vec<Message>,
    input: String,
    path: String,
    backend: Backend,
    ngl: usize,
    ctx: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    status: String,
    model_info: String,
    stats: String,
    tokens_per_sec: String,
    busy: bool,
    error: Option<String>,
    theme_ready: bool,
    arabic: ArabicTextures,
    lang: Lang,
}

impl Default for ForgeApp {
    fn default() -> Self {
        let mut app = Self {
            worker: Worker::spawn(),
            messages: Vec::new(),
            input: String::new(),
            path: String::new(),
            backend: Backend::Auto,
            ngl: 0,
            ctx: 4096,
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            status: "No model loaded".into(),
            model_info: String::new(),
            stats: String::new(),
            tokens_per_sec: String::new(),
            busy: false,
            error: None,
            theme_ready: false,
            arabic: ArabicTextures::default(),
            lang: Lang::En,
        };
        if std::env::var("FORGE_GUI_DEMO").is_ok() {
            app.messages.push(Message {
                role: "user".into(),
                text: "اكتب قصة قصيرة عن مدينة المستقبل.".into(),
            });
            app.messages.push(Message {
                role: "assistant".into(),
                text: "في مدينة المستقبل، كانت العمارات تمتد بين السحاب، والروبوتات تساعد الناس في كل مكان. كان الأطفال يتعلمون في مدارس ذكية، والحدائق تملأ الشوارع بالخضرة. كل صباح، تشرق الشمس على عالمٍ جديد مليء بالأمل والإبداع.".into(),
            });
            app.model_info = "qwen2 0.5B · demo".into();
            app.status = "Ready".into();
        }
        app
    }
}

impl ForgeApp {
    fn localize_status(&self, s: String) -> String {
        if self.lang == Lang::En {
            return s;
        }
        match s.as_str() {
            "No model loaded" => "لا يوجد نموذج محمّل".into(),
            "Ready" => "جاهز".into(),
            "Loading model…" => "جارٍ تحميل النموذج…".into(),
            "Loading GGUF…" => "جارٍ تحميل الملف…".into(),
            "Model unloaded" => "تم إلغاء التحميل".into(),
            "Load a model first" => "حمّل نموذجاً أولاً".into(),
            "Empty prompt" => "المدخل فارغ".into(),
            _ => s,
        }
    }

    fn drain_events(&mut self) {
        loop {
            match self.worker.evt_rx.try_recv() {
                Ok(ev) => match ev {
                    Event::Status(s) => {
                        self.status = self.localize_status(s);
                        self.error = None;
                    }
                    Event::Loaded { info } => {
                        self.model_info = info;
                        self.status = self.localize_status("Ready".into());
                        self.error = None;
                        self.busy = false;
                    }
                    Event::Token(s) => {
                        self.busy = false;
                        if let Some(last) = self.messages.last_mut() {
                            if last.role == "assistant" {
                                last.text.push_str(&s);
                                continue;
                            }
                        }
                        self.messages.push(Message {
                            role: "assistant".into(),
                            text: s,
                        });
                    }
                    Event::Done { stats } => {
                        self.stats = stats.clone();
                        if let Some(part) = stats.split("= ").nth(1) {
                            self.tokens_per_sec = part.split_whitespace().next().unwrap_or("").into();
                        }
                        self.busy = false;
                    }
                    Event::Error(e) => {
                        self.status = self.localize_status(e.clone());
                        self.error = Some(e);
                        self.busy = false;
                    }
                },
                Err(TryRecvError::Empty) | Err(TryRecvError::Disconnected) => break,
            }
        }
    }

    fn send(&mut self) {
        let text = self.input.trim().to_string();
        if text.is_empty() || self.model_info.is_empty() || self.busy {
            return;
        }
        self.messages.push(Message {
            role: "user".into(),
            text: text.clone(),
        });
        self.input.clear();
        self.busy = true;
        self.stats.clear();
        self.tokens_per_sec.clear();
        self.error = None;
        let _ = self.worker.cmd_tx.send(Command::Send {
            text,
            temperature: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
        });
    }

    fn load(&mut self) {
        if self.path.is_empty() {
            return;
        }
        self.messages.clear();
        self.model_info.clear();
        self.busy = true;
        self.status = "Loading model…".into();
        self.error = None;
        let _ = self.worker.cmd_tx.send(Command::Load {
            path: self.path.clone(),
            backend: self.backend,
            ngl: self.ngl,
            ctx: self.ctx,
        });
    }

    fn sidebar(&mut self, ctx: &egui::Context) {
        let sidebar = if self.lang == Lang::Ar {
            egui::SidePanel::right("forge_sidebar")
        } else {
            egui::SidePanel::left("forge_sidebar")
        };
        sidebar
            .exact_width(292.0)
            .frame(
                egui::Frame::new()
                    .fill(PANEL)
                    .inner_margin(egui::Margin::symmetric(18, 20)),
            )
            .show(ctx, |ui| {
                // Brand
                ui.horizontal(|ui| {
                    egui::Frame::new()
                        .fill(ACCENT)
                        .corner_radius(9.0)
                        .inner_margin(egui::Margin::symmetric(8, 4))
                        .show(ui, |ui| {
                            ui.add(
                                egui::Label::new(
                                    RichText::new("F").strong().size(18.0).color(BG),
                                )
                                .selectable(false),
                            );
                        });
                    ui.add_space(6.0);
                    ui.vertical(|ui| {
                        ui.add(
                            egui::Label::new(
                                RichText::new(tr(self.lang, "FORGE", "فورج"))
                                    .strong()
                                    .size(19.0)
                                    .color(TEXT),
                            )
                            .selectable(false),
                        );
                        ui.add(
                            egui::Label::new(
                                RichText::new(tr(
                                    self.lang,
                                    "local inference engine",
                                    "محرك استدلال محلي",
                                ))
                                .small()
                                .color(MUTED),
                            )
                            .selectable(false),
                        );
                    });
                    ui.add_space(6.0);
                    let lang_label = tr(self.lang, "العربية", "English");
                    if ui.button(lang_label).clicked() {
                        self.lang = match self.lang {
                            Lang::En => Lang::Ar,
                            Lang::Ar => Lang::En,
                        };
                    }
                });
                ui.add_space(14.0);

                // Model card
                section(ui, tr(self.lang, "Model", "النموذج"));
                egui::Frame::new()
                    .fill(SURFACE)
                    .stroke(egui::Stroke::new(1.0_f32, BORDER))
                    .corner_radius(12.0)
                    .inner_margin(12.0)
                    .show(ui, |ui| {
                        if self.model_info.is_empty() {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(tr(
                                        self.lang,
                                        "No model loaded",
                                        "لا يوجد نموذج محمّل",
                                    ))
                                    .color(MUTED)
                                    .size(13.0),
                                )
                                .selectable(false),
                            );
                            ui.add(
                                egui::Label::new(
                                    RichText::new(tr(
                                        self.lang,
                                        "Choose a .gguf file below",
                                        "اختر ملف .gguf من الأسفل",
                                    ))
                                    .small()
                                    .color(MUTED),
                                )
                                .selectable(false),
                            );
                        } else {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(&self.model_info)
                                        .size(12.5)
                                        .color(TEXT),
                                )
                                .selectable(false),
                            );
                        }
                    });
                ui.add_space(8.0);

                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut self.path)
                            .hint_text("path/to/model.gguf")
                            .desired_width(152.0),
                    );
                    if ui.button("…").on_hover_text(tr(self.lang, "Browse", "تصفح")).clicked() {
                        if let Some(p) = rfd::FileDialog::new()
                            .add_filter("GGUF", &["gguf"])
                            .pick_file()
                        {
                            self.path = p.to_string_lossy().into_owned();
                        }
                    }
                });
                ui.add_space(5.0);
                ui.horizontal(|ui| {
                    let load_text = if self.busy && self.model_info.is_empty() {
                        tr(self.lang, "Loading…", "جارٍ التحميل…")
                    } else {
                        tr(self.lang, "Load model", "تحميل النموذج")
                    };
                    let load_btn = egui::Button::new(RichText::new(load_text).strong());
                    if ui.add(load_btn).clicked() {
                        self.load();
                    }
                    if ui.button(tr(self.lang, "Unload", "إلغاء التحميل")).clicked() {
                        self.model_info.clear();
                        self.tokens_per_sec.clear();
                        self.stats.clear();
                        let _ = self.worker.cmd_tx.send(Command::Unload);
                    }
                });

                ui.add_space(12.0);
                section(ui, tr(self.lang, "Compute", "الحوسبة"));
                ui.horizontal(|ui| {
                    let labels = if self.lang == Lang::Ar {
                        ["تلقائي", "وحدة المعالجة", "كارت الرسوم"]
                    } else {
                        ["Auto", "CPU", "GPU"]
                    };
                    for (b, label) in [
                        (Backend::Auto, labels[0]),
                        (Backend::Cpu, labels[1]),
                        (Backend::Gpu, labels[2]),
                    ] {
                        let selected = self.backend == b;
                        let btn = egui::Button::new(RichText::new(label).size(12.5))
                            .fill(if selected { ACCENT_SOFT } else { SURFACE })
                            .stroke(egui::Stroke::new(
                                1.0,
                                if selected { ACCENT } else { BORDER },
                            ));
                        if ui.add(btn).clicked() {
                            self.backend = b;
                        }
                    }
                });
                ui.add_space(4.0);
                ui.add(
                    egui::Slider::new(&mut self.ngl, 0..=128)
                        .text(tr(self.lang, "GPU layers", "طبقات الكارت"))
                        .suffix(tr(self.lang, " layers", " طبقة")),
                );
                ui.add(
                    egui::Slider::new(&mut self.ctx, 256..=32768)
                        .text(tr(self.lang, "Context", "السياق"))
                        .logarithmic(true),
                );

                ui.add_space(12.0);
                section(ui, tr(self.lang, "Sampling", "العينات"));
                ui.add(
                    egui::Slider::new(&mut self.temperature, 0.0..=2.0)
                        .text(tr(self.lang, "Temperature", "الحرارة"))
                        .step_by(0.05),
                );
                ui.add(egui::Slider::new(&mut self.top_k, 0..=200).text("Top-k"));
                ui.add(
                    egui::Slider::new(&mut self.top_p, 0.0..=1.0)
                        .text("Top-p")
                        .step_by(0.01),
                );

                ui.add_space(16.0);
                ui.separator();
                ui.add_space(6.0);
                let dot = if self.busy {
                    PURPLE
                } else if self.error.is_some() {
                    DANGER
                } else if self.model_info.is_empty() {
                    MUTED
                } else {
                    ACCENT
                };
                status_pill(ui, dot, &self.status);
                if let Some(err) = &self.error {
                    ui.add_space(3.0);
                    ui.add(
                        egui::Label::new(RichText::new(err).small().color(DANGER)).wrap(),
                    );
                }
                if !self.tokens_per_sec.is_empty() {
                    ui.add_space(4.0);
                    ui.add(
                        egui::Label::new(
                            RichText::new(format!("{} tok/s", self.tokens_per_sec))
                                .small()
                                .strong()
                                .color(ACCENT),
                        )
                        .selectable(false),
                    );
                }
            });
    }

    fn bubble(&mut self, ui: &mut egui::Ui, m: &Message, width: f32) {
        let (fill, stroke_color, badge, badge_color) = match m.role.as_str() {
            "user" => (ACCENT_SOFT, ACCENT, "U", ACCENT),
            "assistant" => (SURFACE, BORDER, "F", PURPLE),
            "error" => (egui::Color32::from_rgb(58, 32, 36), DANGER, "!", DANGER),
            _ => (SURFACE, BORDER, "i", MUTED),
        };
        ui.horizontal(|ui| {
            if m.role == "user" {
                ui.add_space((width - 700.0).max(0.0));
            }
            ui.vertical(|ui| {
                ui.horizontal(|ui| {
                    ui.add(
                        egui::Label::new(
                            RichText::new(badge).strong().size(11.0).color(badge_color),
                        )
                        .selectable(false),
                    );
                    ui.add(
                        egui::Label::new(
                            RichText::new(match m.role.as_str() {
                                "user" => tr(self.lang, "YOU", "أنت"),
                                "assistant" => "FORGE",
                                "error" => tr(self.lang, "ERROR", "خطأ"),
                                _ => tr(self.lang, "SYSTEM", "النظام"),
                            })
                            .small()
                            .strong()
                            .color(badge_color),
                        )
                        .selectable(false),
                    );
                });
                egui::Frame::new()
                    .fill(fill)
                    .stroke(egui::Stroke::new(1.0_f32, stroke_color))
                    .corner_radius(12.0)
                    .inner_margin(egui::Margin {
                        left: 12,
                        right: 12,
                        top: 9,
                        bottom: 9,
                    })
                    .show(ui, |ui| {
                        ui.set_max_width(680.0);
                        if let Some((tex, size)) = self.arabic.texture(
                            ui.ctx(),
                            &m.text,
                            660,
                            14.0,
                            if m.role == "user" {
                                egui::Color32::from_rgb(230, 250, 245)
                            } else {
                                TEXT
                            },
                        ) {
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Min), |ui| {
                                ui.add(egui::Image::new(&tex).fit_to_exact_size(size));
                            });
                        } else {
                            ui.add(egui::Label::new(RichText::new(&m.text).size(14.0)).wrap());
                        }
                    });
            });
        });
        ui.add_space(10.0);
    }

    fn chat(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(BG))
            .show(ctx, |ui| {
                // Header
                ui.horizontal(|ui| {
                    ui.add(
                        egui::Label::new(
                            RichText::new(if self.model_info.is_empty() {
                                tr(self.lang, "No model selected", "لم يتم اختيار نموذج")
                            } else {
                                self.model_info.split('·').next().unwrap_or("Forge").trim()
                            })
                            .strong()
                            .size(15.0)
                            .color(TEXT),
                        )
                        .selectable(false),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if self.busy && ui.button(tr(self.lang, "Stop", "إيقاف")).clicked() {
                            let _ = self.worker.cmd_tx.send(Command::Stop);
                        }
                        if !self.tokens_per_sec.is_empty() {
                            egui::Frame::new()
                                .fill(ACCENT_SOFT)
                                .corner_radius(20.0)
                                .inner_margin(egui::Margin::symmetric(10, 4))
                                .show(ui, |ui| {
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(format!(
                                                "⚡ {} tok/s",
                                                self.tokens_per_sec
                                            ))
                                            .small()
                                            .strong()
                                            .color(ACCENT),
                                        )
                                        .selectable(false),
                                    );
                                });
                        }
                        if self.busy {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(tr(self.lang, "generating…", "جارٍ التوليد…"))
                                        .small()
                                        .color(MUTED),
                                )
                                    .selectable(false),
                            );
                        }
                    });
                });
                ui.separator();

                let available = ui.available_size();
                let scroll = egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .stick_to_bottom(true)
                    .max_height((available.y - 88.0).max(120.0));
                scroll.show(ui, |ui| {
                    ui.vertical(|ui| {
                        ui.add_space(18.0);
                        if self.messages.is_empty() {
                            self.welcome(ui, available.x);
                        } else {
                            for i in 0..self.messages.len() {
                                let m = self.messages[i].clone();
                                self.bubble(ui, &m, available.x);
                            }
                        }
                        ui.add_space(8.0);
                    });
                });

                ui.add_space(6.0);
                if has_arabic(&self.input) {
                    let preview = self.arabic.texture(
                        ui.ctx(),
                        &self.input,
                        (available.x - 60.0).max(100.0) as u32,
                        15.0,
                        ACCENT,
                    );
                    if let Some((tex, size)) = preview {
                        egui::Frame::new()
                            .fill(SURFACE)
                            .stroke(egui::Stroke::new(1.0_f32, ACCENT_SOFT))
                            .corner_radius(10.0)
                            .inner_margin(8.0)
                            .show(ui, |ui| {
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Min), |ui| {
                                    ui.add(egui::Image::new(&tex).fit_to_exact_size(size));
                                });
                            });
                        ui.add_space(4.0);
                    }
                }
                egui::Frame::new()
                    .fill(SURFACE)
                    .stroke(egui::Stroke::new(1.0_f32, BORDER))
                    .corner_radius(14.0)
                    .inner_margin(egui::Margin {
                        left: 14,
                        right: 10,
                        top: 8,
                        bottom: 8,
                    })
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            let response = ui.add(
                                egui::TextEdit::singleline(&mut self.input)
                                    .hint_text(tr(
                                        self.lang,
                                        "Message Forge…",
                                        "اكتب رسالة إلى فورج…",
                                    ))
                                    .desired_width(available.x - 92.0)
                                    .frame(false),
                            );
                            let send = egui::Button::new(
                                RichText::new(tr(self.lang, "Send", "إرسال"))
                                    .strong()
                                    .size(13.5)
                                    .color(BG),
                            )
                            .fill(ACCENT)
                            .corner_radius(10.0)
                            .min_size(egui::vec2(74.0, 32.0));
                            if ui.add(send).clicked()
                                || (response.lost_focus()
                                    && ui.input(|i| i.key_pressed(egui::Key::Enter)))
                            {
                                self.send();
                                response.request_focus();
                            }
                        });
                    });
                ui.add(
                    egui::Label::new(
                        RichText::new(tr(
                            self.lang,
                            "Enter to send · Shift+Enter for newline (planned)",
                            "Enter للإرسال · Shift+Enter لسطر جديد (قريباً)",
                        ))
                        .size(10.5)
                        .color(MUTED),
                    )
                    .selectable(false),
                );
            });
    }

    fn welcome(&mut self, ui: &mut egui::Ui, width: f32) {
        ui.add_space((width * 0.12).min(90.0));
        ui.vertical_centered(|ui| {
            ui.add(
                egui::Label::new(
                    RichText::new(" F ")
                        .size(32.0)
                        .strong()
                        .color(BG)
                        .background_color(ACCENT),
                )
                .selectable(false),
            );
            ui.add_space(10.0);
            ui.add(
                egui::Label::new(
                    RichText::new(tr(
                        self.lang,
                        "Local inference, your machine",
                        "استدلال محلي على جهازك",
                    ))
                    .strong()
                    .size(20.0)
                    .color(TEXT),
                )
                .selectable(false),
            );
            ui.add_space(4.0);
            ui.add(
                egui::Label::new(
                    RichText::new(tr(
                        self.lang,
                        "Load a GGUF model from the sidebar to begin.",
                        "حمّل نموذج GGUF من الشريط الجانبي للبدء.",
                    ))
                    .color(MUTED),
                )
                .selectable(false),
            );
            ui.add_space(18.0);
        });

        let suggestions = [
            ("Explain", "Explain what a GGUF file is in simple terms."),
            ("Code", "Write a Rust function that reverses a string."),
            ("Arabic", "اكتب قصة قصيرة عن مدينة المستقبل."),
        ];
        ui.horizontal(|ui| {
            ui.add_space((width - 250.0).max(0.0) * 0.5);
            ui.spacing_mut().item_spacing = egui::vec2(8.0, 8.0);
            for (label, text) in suggestions {
                let btn = egui::Button::new(RichText::new(label).size(12.5))
                    .fill(SURFACE)
                    .stroke(egui::Stroke::new(1.0_f32, BORDER))
                    .corner_radius(9.0);
                if ui.add(btn).clicked() {
                    self.input = text.to_string();
                }
            }
        });
    }
}

impl eframe::App for ForgeApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if !self.theme_ready {
            install_fonts(ctx);
            apply(ctx);
            self.theme_ready = true;
        }
        self.drain_events();
        self.sidebar(ctx);
        self.chat(ctx);
        ctx.request_repaint();
    }
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Forge")
            .with_inner_size([1180.0, 800.0])
            .with_min_inner_size([860.0, 600.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Forge",
        options,
        Box::new(|_cc| Ok(Box::new(ForgeApp::default()))),
    )
}
