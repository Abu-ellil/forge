//! Forge desktop UI (egui/eframe).

mod worker;

use std::sync::mpsc::TryRecvError;

use eframe::egui;
use worker::{Backend, Command, Event, Worker};

#[derive(Default)]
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
    busy: bool,
    show_settings: bool,
}

impl Default for ForgeApp {
    fn default() -> Self {
        Self {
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
            busy: false,
            show_settings: true,
        }
    }
}

impl ForgeApp {
    fn drain_events(&mut self) {
        loop {
            match self.worker.evt_rx.try_recv() {
                Ok(ev) => match ev {
                    Event::Status(s) => self.status = s,
                    Event::Loaded { info } => {
                        self.model_info = info.clone();
                        self.status = "Ready".into();
                        self.busy = false;
                        self.messages.push(Message {
                            role: "system".into(),
                            text: format!("Loaded {info}"),
                        });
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
                        self.stats = stats;
                        self.busy = false;
                    }
                    Event::Error(e) => {
                        self.status = e.clone();
                        self.messages.push(Message {
                            role: "error".into(),
                            text: e,
                        });
                        self.busy = false;
                    }
                },
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => break,
            }
        }
    }

    fn send(&mut self) {
        let text = self.input.trim().to_string();
        if text.is_empty() || self.model_info.is_empty() {
            return;
        }
        self.messages.push(Message {
            role: "user".into(),
            text: text.clone(),
        });
        self.input.clear();
        self.busy = true;
        self.stats.clear();
    let _ = self.worker.cmd_tx.send(Command::Send {
        text,
        temperature: self.temperature,
        top_k: self.top_k,
        top_p: self.top_p,
    });
    }

    fn ui(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default().show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading("Forge");
                ui.label(egui::RichText::new("GGUF inference · Rust + Vulkan").weak());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("Settings").clicked() {
                        self.show_settings = !self.show_settings;
                    }
                });
            });
            ui.separator();

            if self.show_settings {
                egui::Frame::new()
                    .fill(ui.visuals().panel_fill)
                    .inner_margin(8.0)
                    .corner_radius(6.0)
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label("Model:");
                            ui.text_edit_singleline(&mut self.path);
                            if ui.button("Browse…").clicked() {
                                if let Some(p) = rfd::FileDialog::new()
                                    .add_filter("GGUF", &["gguf"])
                                    .pick_file()
                                {
                                    self.path = p.to_string_lossy().into_owned();
                                }
                            }
                        });
                        ui.horizontal(|ui| {
                            ui.label("Backend:");
                            ui.radio_value(&mut self.backend, Backend::Auto, "Auto")
                                .on_hover_text("GPU when available, otherwise CPU");
                            ui.radio_value(&mut self.backend, Backend::Cpu, "CPU");
                            ui.radio_value(&mut self.backend, Backend::Gpu, "GPU");
                            ui.add(egui::Slider::new(&mut self.ngl, 0..=128).text("GPU layers"));
                        });
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::Slider::new(&mut self.ctx, 256..=32768).text("Context"),
                            );
                            ui.add(
                                egui::DragValue::new(&mut self.temperature)
                                    .speed(0.05)
                                    .range(0.0..=2.0)
                                    .prefix("temp "),
                            );
                            ui.add(egui::DragValue::new(&mut self.top_k).prefix("top-k "));
                            ui.add(
                                egui::DragValue::new(&mut self.top_p)
                                    .speed(0.05)
                                    .range(0.0..=1.0)
                                    .prefix("top-p "),
                            );
                        });
                        ui.horizontal(|ui| {
                            if ui.button("Load model").clicked() && !self.path.is_empty() {
                                self.messages.clear();
                                self.model_info.clear();
                                self.busy = true;
                                self.status = "Loading…".into();
                                let _ = self.worker.cmd_tx.send(Command::Load {
                                    path: self.path.clone(),
                                    backend: self.backend,
                                    ngl: self.ngl,
                                    ctx: self.ctx,
                                });
                            }
                            if ui.button("Unload").clicked() {
                                self.model_info.clear();
                                let _ = self.worker.cmd_tx.send(Command::Unload);
                            }
                            if ui.button("Clear chat").clicked() {
                                self.messages.clear();
                            }
                            if self.busy && ui.button("Stop").clicked() {
                                let _ = self.worker.cmd_tx.send(Command::Stop);
                            }
                            ui.label(&self.status);
                        });
                        if !self.model_info.is_empty() {
                            ui.label(egui::RichText::new(&self.model_info).small().weak());
                        }
                        if !self.stats.is_empty() {
                            ui.label(egui::RichText::new(&self.stats).small().strong());
                        }
                    });
                ui.separator();
            }

            let available = ui.available_size();
            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .stick_to_bottom(true)
                .max_height((available.y - 70.0).max(100.0))
                .show(ui, |ui| {
                    ui.vertical(|ui| {
                        for m in &self.messages {
                            let (color, name) = match m.role.as_str() {
                                "user" => (egui::Color32::from_rgb(120, 190, 255), "You"),
                                "assistant" => (egui::Color32::from_rgb(160, 230, 160), "Forge"),
                                "system" => (egui::Color32::GRAY, "System"),
                                "error" => (egui::Color32::from_rgb(255, 130, 130), "Error"),
                                _ => (egui::Color32::WHITE, m.role.as_str()),
                            };
                            ui.horizontal_wrapped(|ui| {
                                ui.label(egui::RichText::new(format!("{name}: ")).color(color).strong());
                                ui.label(&m.text);
                            });
                            ui.add_space(4.0);
                        }
                    });
                });

            ui.separator();
            ui.horizontal(|ui| {
                let response = ui.add(
                    egui::TextEdit::singleline(&mut self.input)
                        .hint_text("Type a message…")
                        .desired_width(available.x - 90.0),
                );
                if (response.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)))
                    || ui.button("Send").clicked()
                {
                    self.send();
                    response.request_focus();
                }
            });
        });
    }
}

impl eframe::App for ForgeApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.drain_events();
        self.ui(ctx);
        ctx.request_repaint();
    }
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Forge")
            .with_inner_size([980.0, 720.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Forge",
        options,
        Box::new(|_cc| Ok(Box::new(ForgeApp::default()))),
    )
}
