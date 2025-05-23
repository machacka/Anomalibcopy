import sys
import time
import os 
from pathlib import Path 
import torch 
import cv2 
import numpy as np 

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QTabWidget, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QComboBox, QProgressBar, QGroupBox,
    QFormLayout, QListWidget, QStatusBar, QFileDialog
)
from PyQt6.QtGui import QImage, QPixmap 
from PyQt6.QtCore import Qt, QThread, pyqtSignal

from anomalib.data import Folder
from anomalib.models import Padim, Patchcore, Cflow, EfficientAd, Dfm 
from anomalib.engine import Engine
from pytorch_lightning import Callback 
from anomalib.deploy import Inferencer

def convert_cv_to_qpixmap(cv_img, width=200, height=200):
    try:
        if cv_img is None: return QPixmap()
        
        # Ensure data is contiguous
        if not cv_img.flags['C_CONTIGUOUS']:
            cv_img = np.ascontiguousarray(cv_img)

        if len(cv_img.shape) == 2: # Grayscale
            height_cv, width_cv = cv_img.shape
            bytes_per_line = width_cv
            q_img = QImage(cv_img.data, width_cv, height_cv, bytes_per_line, QImage.Format.Format_Grayscale8)
        elif len(cv_img.shape) == 3: 
            if cv_img.shape[2] == 3: # RGB (assuming it's already RGB)
                height_cv, width_cv, channel = cv_img.shape
                bytes_per_line = 3 * width_cv
                q_img = QImage(cv_img.data, width_cv, height_cv, bytes_per_line, QImage.Format.Format_RGB888)
            elif cv_img.shape[2] == 4: # RGBA
                height_cv, width_cv, channel = cv_img.shape
                bytes_per_line = 4 * width_cv
                q_img = QImage(cv_img.data, width_cv, height_cv, bytes_per_line, QImage.Format.Format_RGBA8888)
            else: return QPixmap() 
        else: return QPixmap() 
        return QPixmap.fromImage(q_img).scaled(width, height, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
    except Exception as e: print(f"Error in convert_cv_to_qpixmap: {e}"); return QPixmap()

class GuiProgressCallback(Callback):
    epoch_progress_signal = pyqtSignal(int, int) 
    batch_progress_signal = pyqtSignal(int, int) 
    def __init__(self): super().__init__(); self.current_epoch = 0; self.total_epochs = 0; self.current_batch = 0; self.total_batches_in_epoch = 0
    def on_train_epoch_start(self, trainer, pl_module):
        self.current_epoch = trainer.current_epoch; self.total_epochs = trainer.max_epochs
        if trainer.train_dataloader: self.total_batches_in_epoch = len(trainer.train_dataloader)
        else: self.total_batches_in_epoch = 0
        self.epoch_progress_signal.emit(self.current_epoch, self.total_epochs)
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.current_batch = batch_idx + 1; self.batch_progress_signal.emit(self.current_batch, self.total_batches_in_epoch)
    def on_train_epoch_end(self, trainer, pl_module): self.epoch_progress_signal.emit(trainer.current_epoch + 1, trainer.max_epochs)

class TrainingThread(QThread):
    progress_updated = pyqtSignal(int); training_finished = pyqtSignal(bool, str, object); status_message_updated = pyqtSignal(str)
    def __init__(self, dataset_path, model_name, learning_rate, epochs, parent=None):
        super().__init__(parent); self.dataset_path = dataset_path; self.model_name = model_name; self.learning_rate = learning_rate; self.epochs = epochs; self.trained_model = None 
    def run(self):
        self.status_message_updated.emit(f"Preparing training for {self.model_name}...")
        try:
            data_module = Folder(root=self.dataset_path, image_size=256, train_batch_size=4, eval_batch_size=4, task="segmentation", num_workers=0)
            self.status_message_updated.emit("Data module prepared.")
            if self.model_name == "Padim": model = Padim(lr=self.learning_rate)
            elif self.model_name == "Patchcore": model = Patchcore() 
            elif self.model_name == "Cflow": model = Cflow(lr=self.learning_rate)
            elif self.model_name == "EfficientAd": model = EfficientAd() 
            elif self.model_name == "DFM": model = Dfm() 
            else: raise ValueError(f"Unsupported model: {self.model_name}")
            self.status_message_updated.emit(f"{self.model_name} model instantiated.")
            gui_progress_callback = GuiProgressCallback(); gui_progress_callback.epoch_progress_signal.connect(self.handle_epoch_progress); gui_progress_callback.batch_progress_signal.connect(self.handle_batch_progress)
            temp_output_dir = Path(os.getcwd()) / "temp_anomalib_training_output"; temp_output_dir.mkdir(parents=True, exist_ok=True)
            engine = Engine(default_root_dir=str(temp_output_dir), max_epochs=self.epochs, callbacks=[gui_progress_callback], devices="auto", accelerator="auto")
            self.status_message_updated.emit("Training engine prepared. Starting fit..."); engine.fit(model=model, datamodule=data_module)
            self.trained_model = model; self.status_message_updated.emit("Training fit completed."); self.training_finished.emit(True, "Training completed successfully.", self.trained_model)
        except Exception as e: self.status_message_updated.emit(f"Error during training: {str(e)}"); self.training_finished.emit(False, f"Training failed: {str(e)}", None)
    def handle_epoch_progress(self, current_epoch, total_epochs):
        progress = 0; 
        if total_epochs > 0: progress = int(((current_epoch +1) / total_epochs) * 100) 
        self.progress_updated.emit(progress); self.status_message_updated.emit(f"Epoch {current_epoch + 1}/{total_epochs} completed.")
        if current_epoch + 1 == total_epochs: self.progress_updated.emit(100)
    def handle_batch_progress(self, current_batch, total_batches): 
        if total_batches > 0: batch_progress_percent = int((current_batch / total_batches) * 100)

class InferenceThread(QThread):
    inference_started_signal = pyqtSignal(str)
    inference_result_signal = pyqtSignal(str, QPixmap, QPixmap, float)
    inference_progress_signal = pyqtSignal(int)
    inference_finished_signal = pyqtSignal(str)
    error_signal = pyqtSignal(str)

    def __init__(self, anomalib_model_instance, image_paths_list, parent=None):
        super().__init__(parent)
        self.model_instance = anomalib_model_instance
        self.image_paths = image_paths_list

    def run(self):
        try:
            if self.model_instance is None: self.error_signal.emit("Model for inference is not loaded."); return
            
            # Ensure model is in eval mode and on CPU for broader compatibility in thread if not handled by Inferencer
            self.model_instance.eval()
            self.model_instance.cpu() # Or ensure Inferencer handles device placement

            inferencer = Inferencer(model=self.model_instance, task="segmentation", device="cpu") # Specify CPU for inferencer
            
            total_images = len(self.image_paths)
            for idx, image_path_str in enumerate(self.image_paths):
                image_path = Path(image_path_str)
                self.inference_started_signal.emit(f"Processing: {image_path.name} ({idx+1}/{total_images})")
                
                cv_image_bgr = cv2.imread(str(image_path))
                if cv_image_bgr is None: self.error_signal.emit(f"Could not read image: {image_path_str}"); continue
                
                cv_image_rgb = cv2.cvtColor(cv_image_bgr, cv2.COLOR_BGR2RGB)
                input_qpixmap = convert_cv_to_qpixmap(cv_image_rgb) # For display

                # Inferencer expects image path or numpy array (BGR by default if from cv2.imread)
                predictions = inferencer.predict(image=str(image_path)) 
                
                anomaly_map_np = predictions.anomaly_map 
                pred_score = predictions.pred_score if predictions.pred_score is not None else 0.0

                heatmap_qpixmap = QPixmap()
                if anomaly_map_np is not None and anomaly_map_np.size > 0 :
                    norm_anomaly_map = cv2.normalize(anomaly_map_np, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                    heatmap_cv = cv2.applyColorMap(norm_anomaly_map, cv2.COLORMAP_JET)
                    heatmap_qpixmap = convert_cv_to_qpixmap(heatmap_cv) # Already RGB after colormap
                
                self.inference_result_signal.emit(str(image_path), input_qpixmap, heatmap_qpixmap, float(pred_score))
                self.inference_progress_signal.emit(int(((idx + 1) / total_images) * 100))
                time.sleep(0.05) 

            self.inference_finished_signal.emit("Testing completed for all selected images.")
        except Exception as e:
            self.error_signal.emit(f"Error during inference: {str(e)}")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Anomalib GUI"); self.setGeometry(100, 100, 900, 700)
        self.selected_dataset_path = None; self.selected_model_name = ""; self.learning_rate = 0.0; self.epochs = 0
        self.training_thread = None; self.trained_model_from_thread = None 
        self.anomalib_models = ["Padim", "Cflow", "Patchcore", "EfficientAd", "DFM"] 
        self.selected_model_name_testing = ""; self.model_for_testing = None; self.selected_image_paths_for_testing = []
        self.inference_thread = None; self.test_results_cache = {}

        self.tabs = QTabWidget(); self.setCentralWidget(self.tabs)
        self.training_tab = QWidget(); self.tabs.addTab(self.training_tab, "Training Mode"); self.init_training_tab_ui()
        self.testing_tab = QWidget(); self.tabs.addTab(self.testing_tab, "Testing Mode"); self.init_testing_tab_ui()
        self.statusBar = QStatusBar(); self.setStatusBar(self.statusBar); self.statusBar.showMessage("Ready")

    def init_training_tab_ui(self):
        layout = QVBoxLayout(); self.training_tab.setLayout(layout)
        dataset_group = QGroupBox("Dataset Selection"); dataset_layout = QHBoxLayout(); dataset_group.setLayout(dataset_layout)
        self.dataset_label = QLabel("Dataset Folder:"); self.dataset_path_edit = QLineEdit(); self.dataset_path_edit.setReadOnly(True)
        self.browse_dataset_button = QPushButton("Browse..."); self.browse_dataset_button.clicked.connect(self.browse_dataset_folder)
        dataset_layout.addWidget(self.dataset_label); dataset_layout.addWidget(self.dataset_path_edit); dataset_layout.addWidget(self.browse_dataset_button); layout.addWidget(dataset_group)
        model_params_group = QGroupBox("Model Configuration"); model_params_form_layout = QFormLayout(); model_params_group.setLayout(model_params_form_layout)
        self.model_name_combo = QComboBox(); self.model_name_combo.addItems(self.anomalib_models)
        if self.anomalib_models: self.selected_model_name = self.model_name_combo.currentText()
        self.model_name_combo.currentTextChanged.connect(self.update_model_name); model_params_form_layout.addRow(QLabel("Model Name:"), self.model_name_combo)
        self.learning_rate_edit = QLineEdit("0.001"); self.update_learning_rate(self.learning_rate_edit.text()); self.learning_rate_edit.textChanged.connect(self.update_learning_rate); model_params_form_layout.addRow(QLabel("Learning Rate:"), self.learning_rate_edit)
        self.epochs_edit = QLineEdit("1"); self.update_epochs(self.epochs_edit.text()); self.epochs_edit.textChanged.connect(self.update_epochs); model_params_form_layout.addRow(QLabel("Epochs:"), self.epochs_edit); layout.addWidget(model_params_group)
        training_controls_group = QGroupBox("Training Controls"); training_controls_layout = QVBoxLayout(); training_controls_group.setLayout(training_controls_layout)
        self.start_training_button = QPushButton("Start Training"); self.start_training_button.clicked.connect(self.start_training_process)
        self.training_progress_bar = QProgressBar(); training_controls_layout.addWidget(self.start_training_button); training_controls_layout.addWidget(self.training_progress_bar); layout.addWidget(training_controls_group)
        model_management_group = QGroupBox("Manage Model"); model_management_layout = QFormLayout(); model_management_group.setLayout(model_management_layout)
        self.save_model_button = QPushButton("Save Model"); self.save_model_button.setEnabled(False); self.save_model_button.clicked.connect(self.save_trained_model); model_management_layout.addRow(self.save_model_button)
        self.load_model_button_training = QPushButton("Load Model"); self.load_model_button_training.clicked.connect(self.load_model_for_training); model_management_layout.addRow(self.load_model_button_training)
        self.loaded_model_path_edit_training = QLineEdit(); self.loaded_model_path_edit_training.setReadOnly(True); model_management_layout.addRow(QLabel("Loaded Model:"), self.loaded_model_path_edit_training); layout.addWidget(model_management_group)
        layout.addStretch()

    def browse_dataset_folder(self):
        folder_path = QFileDialog.getExistingDirectory(self, "Select Dataset Folder")
        if folder_path: self.dataset_path_edit.setText(folder_path); self.selected_dataset_path = folder_path; self.statusBar.showMessage(f"Dataset folder selected: {folder_path}")
        else: self.statusBar.showMessage("Dataset folder selection cancelled.")
    def update_model_name(self, model_name):
        self.selected_model_name = model_name; self.statusBar.showMessage(f"Training Model selected: {self.selected_model_name}"); self.trained_model_from_thread = None; self.save_model_button.setEnabled(False); self.loaded_model_path_edit_training.clear()
    def update_learning_rate(self, text):
        try: lr = float(text)
        except ValueError: self.learning_rate = 0.0; self.statusBar.showMessage("Invalid learning rate: must be a number. Reset to 0.0."); return
        if lr <= 0: self.learning_rate = 0.0; self.statusBar.showMessage("Invalid learning rate: must be a positive number.")
        else: self.learning_rate = lr; self.statusBar.showMessage(f"Learning rate set to: {self.learning_rate}")
    def update_epochs(self, text):
        try: epochs_val = int(text)
        except ValueError: self.epochs = 0; self.statusBar.showMessage("Invalid epochs: must be an integer. Reset to 0."); return
        if epochs_val <= 0: self.epochs = 0; self.statusBar.showMessage("Invalid epochs: must be a positive integer.")
        else: self.epochs = epochs_val; self.statusBar.showMessage(f"Epochs set to: {self.epochs}")
    def start_training_process(self):
        if not self.selected_dataset_path: self.statusBar.showMessage("Error: Dataset folder not selected."); return
        if not self.selected_model_name: self.statusBar.showMessage("Error: Model not selected."); return
        if self.learning_rate <= 0 and self.selected_model_name in ["Padim", "Cflow"]: self.statusBar.showMessage("Error: Learning rate must be a positive number for this model."); return
        if self.epochs <= 0: self.statusBar.showMessage("Error: Epochs must be a positive integer."); return
        self.start_training_button.setEnabled(False); self.save_model_button.setEnabled(False); self.training_progress_bar.setValue(0)
        self.training_thread = TrainingThread(self.selected_dataset_path, self.selected_model_name, self.learning_rate, self.epochs)
        self.training_thread.progress_updated.connect(self.update_training_progress); self.training_thread.status_message_updated.connect(self.statusBar.showMessage); self.training_thread.training_finished.connect(self.on_training_finished)
        self.training_thread.start()
    def update_training_progress(self, value): self.training_progress_bar.setValue(value)
    def on_training_finished(self, success, message, model_instance): 
        self.start_training_button.setEnabled(True); self.statusBar.showMessage(message)
        if success and model_instance: self.save_model_button.setEnabled(True); self.trained_model_from_thread = model_instance; print(f"Trained model {type(model_instance)} stored in main window.")
        else: self.trained_model_from_thread = None; self.save_model_button.setEnabled(False) 
        if self.training_thread and self.training_thread.isFinished(): self.training_thread.deleteLater(); self.training_thread = None
    def save_trained_model(self):
        if not self.trained_model_from_thread: self.statusBar.showMessage("Error: No trained model available to save."); return
        default_filename = f"{self.selected_model_name.lower()}_model.pth"; file_path, _ = QFileDialog.getSaveFileName(self, "Save Trained Model", default_filename, "PyTorch Model Files (*.pth *.ckpt)")
        if file_path:
            try: torch.save(self.trained_model_from_thread.state_dict(), file_path); self.statusBar.showMessage(f"Model saved successfully to {file_path}"); print(f"Model state_dict saved to {file_path}")
            except Exception as e: self.statusBar.showMessage(f"Error saving model: {str(e)}"); print(f"Error saving model: {str(e)}")
        else: self.statusBar.showMessage("Model saving cancelled.")
    def load_model_for_training(self):
        model_architecture_name = self.model_name_combo.currentText();
        if not model_architecture_name: self.statusBar.showMessage("Error: Please select a model architecture first."); return
        file_path, _ = QFileDialog.getOpenFileName(self, "Load Trained Model", "", "PyTorch Model Files (*.pth *.ckpt)")
        if file_path:
            self.loaded_model_path_edit_training.setText(file_path)
            try:
                self.statusBar.showMessage(f"Loading model {Path(file_path).name} for {model_architecture_name}...")
                if model_architecture_name == "Padim": model = Padim()
                elif model_architecture_name == "Patchcore": model = Patchcore()
                elif model_architecture_name == "Cflow": model = Cflow()
                elif model_architecture_name == "EfficientAd": model = EfficientAd()
                elif model_architecture_name == "DFM": model = Dfm()
                else: self.statusBar.showMessage(f"Error: Model architecture {model_architecture_name} not supported for loading."); return
                model.load_state_dict(torch.load(file_path, map_location=torch.device('cpu'))); model.eval() 
                self.trained_model_from_thread = model; self.save_model_button.setEnabled(True) 
                self.statusBar.showMessage(f"Model {Path(file_path).name} loaded successfully for {model_architecture_name}.")
                print(f"Model {Path(file_path).name} loaded and set as active training model.")
            except FileNotFoundError: self.statusBar.showMessage(f"Error: Model file not found at {file_path}."); self.loaded_model_path_edit_training.clear()
            except RuntimeError as e: self.statusBar.showMessage(f"Error: Failed to load model state_dict. Mismatch or corrupt file? {e}"); self.loaded_model_path_edit_training.clear(); self.trained_model_from_thread = None; self.save_model_button.setEnabled(False)
            except Exception as e: self.statusBar.showMessage(f"An unexpected error occurred: {str(e)}"); self.loaded_model_path_edit_training.clear(); self.trained_model_from_thread = None; self.save_model_button.setEnabled(False)
        else: self.statusBar.showMessage("Model loading cancelled.")

    def init_testing_tab_ui(self): 
        layout = QVBoxLayout(); self.testing_tab.setLayout(layout)
        model_selection_group = QGroupBox("Model Selection"); model_selection_layout = QFormLayout(); model_selection_group.setLayout(model_selection_layout)
        self.model_name_combo_testing = QComboBox(); self.model_name_combo_testing.addItems(self.anomalib_models)
        if self.anomalib_models: self.selected_model_name_testing = self.model_name_combo_testing.currentText()
        self.model_name_combo_testing.currentTextChanged.connect(self.update_model_name_testing); model_selection_layout.addRow(QLabel("Model Architecture:"), self.model_name_combo_testing)
        self.current_model_path_edit_testing = QLineEdit(); self.current_model_path_edit_testing.setReadOnly(True); model_selection_layout.addRow(QLabel("Loaded Model Path:"), self.current_model_path_edit_testing)
        self.load_model_button_testing = QPushButton("Load Model for Testing"); self.load_model_button_testing.clicked.connect(self.load_model_for_testing_tab); model_selection_layout.addRow(self.load_model_button_testing); layout.addWidget(model_selection_group)
        image_selection_group = QGroupBox("Image Selection"); image_selection_layout = QVBoxLayout(); image_selection_group.setLayout(image_selection_layout)
        self.select_images_button_testing = QPushButton("Select Image(s)..."); self.select_images_button_testing.clicked.connect(self.select_images_for_testing); image_selection_layout.addWidget(self.select_images_button_testing)
        self.image_list_widget_testing = QListWidget(); self.image_list_widget_testing.setFixedHeight(150); self.image_list_widget_testing.itemClicked.connect(self.display_selected_test_image_result); image_selection_layout.addWidget(self.image_list_widget_testing); layout.addWidget(image_selection_group)
        testing_controls_group = QGroupBox("Testing Controls"); testing_controls_layout = QVBoxLayout(); testing_controls_group.setLayout(testing_controls_layout) 
        self.run_test_button = QPushButton("Run Test"); self.run_test_button.clicked.connect(self.start_inference_process); testing_controls_layout.addWidget(self.run_test_button)
        self.testing_progress_bar = QProgressBar(); self.testing_progress_bar.setValue(0); testing_controls_layout.addWidget(self.testing_progress_bar); layout.addWidget(testing_controls_group) 
        results_display_group = QGroupBox("Test Results"); results_display_layout = QGridLayout(); results_display_group.setLayout(results_display_layout)
        results_display_layout.addWidget(QLabel("Input Image:"), 0, 0); self.input_image_label = QLabel("Input image will be shown here."); self.input_image_label.setFixedSize(200, 200); self.input_image_label.setAlignment(Qt.AlignmentFlag.AlignCenter); self.input_image_label.setStyleSheet("border: 1px solid gray;"); results_display_layout.addWidget(self.input_image_label, 1, 0)
        results_display_layout.addWidget(QLabel("Anomaly Map:"), 0, 1); self.anomaly_map_label = QLabel("Anomaly map will be shown here."); self.anomaly_map_label.setFixedSize(200, 200); self.anomaly_map_label.setAlignment(Qt.AlignmentFlag.AlignCenter); self.anomaly_map_label.setStyleSheet("border: 1px solid gray;"); results_display_layout.addWidget(self.anomaly_map_label, 1, 1)
        score_layout = QFormLayout(); self.anomaly_score_edit = QLineEdit(); self.anomaly_score_edit.setReadOnly(True); score_layout.addRow(QLabel("Anomaly Score:"), self.anomaly_score_edit); results_display_layout.addLayout(score_layout, 2, 0, 1, 2); layout.addWidget(results_display_group)
        layout.addStretch() 

    def update_model_name_testing(self, model_name): 
        self.selected_model_name_testing = model_name; self.statusBar.showMessage(f"Testing Model Architecture selected: {self.selected_model_name_testing}"); self.model_for_testing = None; self.current_model_path_edit_testing.clear()
    def load_model_for_testing_tab(self): 
        model_architecture_name = self.model_name_combo_testing.currentText()
        if not model_architecture_name: self.statusBar.showMessage("Error: Please select a model architecture for testing first."); return
        file_path, _ = QFileDialog.getOpenFileName(self, "Load Model for Testing", "", "PyTorch Model Files (*.pth *.ckpt)")
        if file_path:
            self.current_model_path_edit_testing.setText(file_path)
            try:
                self.statusBar.showMessage(f"Loading model {Path(file_path).name} for {model_architecture_name} (Testing)...")
                if model_architecture_name == "Padim": model = Padim()
                elif model_architecture_name == "Patchcore": model = Patchcore()
                elif model_architecture_name == "Cflow": model = Cflow()
                elif model_architecture_name == "EfficientAd": model = EfficientAd()
                elif model_architecture_name == "DFM": model = Dfm()
                else: self.statusBar.showMessage(f"Error: Model architecture {model_architecture_name} not supported."); return
                model.load_state_dict(torch.load(file_path, map_location=torch.device('cpu'))); model.eval() 
                self.model_for_testing = model; self.statusBar.showMessage(f"Model {Path(file_path).name} loaded successfully for testing."); print(f"Model {Path(file_path).name} loaded and ready for testing.")
            except FileNotFoundError: self.statusBar.showMessage(f"Error: Model file not found at {file_path}."); self.current_model_path_edit_testing.clear()
            except RuntimeError as e: self.statusBar.showMessage(f"Error: Failed to load model state_dict. Mismatch or corrupt file? {e}"); self.current_model_path_edit_testing.clear(); self.model_for_testing = None
            except Exception as e: self.statusBar.showMessage(f"An unexpected error occurred during model loading: {str(e)}"); self.current_model_path_edit_testing.clear(); self.model_for_testing = None
        else: self.statusBar.showMessage("Testing model loading cancelled.")
    def select_images_for_testing(self): 
        file_paths, _ = QFileDialog.getOpenFileNames(self, "Select Image(s) for Testing", "", "Image Files (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        if file_paths:
            self.selected_image_paths_for_testing = file_paths; self.image_list_widget_testing.clear() 
            for path in file_paths: self.image_list_widget_testing.addItem(Path(path).name) 
            self.statusBar.showMessage(f"{len(file_paths)} image(s) selected for testing.")
            self.test_results_cache.clear(); self.input_image_label.clear(); self.anomaly_map_label.clear(); self.anomaly_score_edit.clear()
        else: self.statusBar.showMessage("Image selection cancelled.")

    def start_inference_process(self): 
        if not self.model_for_testing: self.statusBar.showMessage("Error: No model loaded for testing."); return
        if not self.selected_image_paths_for_testing: self.statusBar.showMessage("Error: No images selected for testing."); return
        self.run_test_button.setEnabled(False); self.testing_progress_bar.setValue(0); self.test_results_cache.clear()
        self.inference_thread = InferenceThread(self.model_for_testing, self.selected_image_paths_for_testing)
        self.inference_thread.inference_started_signal.connect(self.handle_inference_started)
        self.inference_thread.inference_result_signal.connect(self.handle_inference_result)
        self.inference_thread.inference_progress_signal.connect(self.update_testing_progress)
        self.inference_thread.inference_finished_signal.connect(self.handle_inference_finished)
        self.inference_thread.error_signal.connect(self.handle_inference_error)
        self.inference_thread.start()

    def handle_inference_started(self, image_path_message): 
        self.statusBar.showMessage(image_path_message)
        # Only clear displays if it's the very first image of a new "Run Test" batch
        if self.testing_progress_bar.value() == 0 and not self.test_results_cache:
             self.input_image_label.clear(); self.anomaly_map_label.clear(); self.anomaly_score_edit.clear()

    def handle_inference_result(self, image_path_str, input_pixmap, heatmap_pixmap, score): 
        image_name = Path(image_path_str).name
        self.test_results_cache[image_name] = {"input": input_pixmap, "heatmap": heatmap_pixmap, "score": score, "path": image_path_str}
        
        current_list_item = self.image_list_widget_testing.currentItem()
        # If the processed image is the one currently selected in the list, display its results.
        # Or if no item is selected, and this is the first result, display it and select the first item.
        if current_list_item and current_list_item.text() == image_name:
            self.display_cached_result(image_name)
        elif not current_list_item and self.image_list_widget_testing.count() > 0 and self.image_list_widget_testing.item(0).text() == image_name:
             self.image_list_widget_testing.setCurrentRow(0) # This will also trigger display_selected_test_image_result

    def display_selected_test_image_result(self, item): 
        if item: self.display_cached_result(item.text())

    def display_cached_result(self, image_name_key): 
        if image_name_key in self.test_results_cache:
            result = self.test_results_cache[image_name_key]
            self.input_image_label.setPixmap(result["input"])
            self.anomaly_map_label.setPixmap(result["heatmap"])
            self.anomaly_score_edit.setText(f"{result['score']:.4f}")
            # self.statusBar.showMessage(f"Displaying result for: {image_name_key}") # This can be noisy
            # Ensure the item is selected in the list if it's not already
            for i in range(self.image_list_widget_testing.count()):
                if self.image_list_widget_testing.item(i).text() == image_name_key:
                    if not self.image_list_widget_testing.item(i).isSelected():
                        self.image_list_widget_testing.setCurrentRow(i)
                    break
        else: # Should not happen if logic is correct
            self.input_image_label.clear(); self.anomaly_map_label.clear(); self.anomaly_score_edit.clear()
            self.statusBar.showMessage(f"No cached result for {image_name_key}")


    def update_testing_progress(self, value): 
        self.testing_progress_bar.setValue(value)

    def handle_inference_finished(self, message): 
        self.run_test_button.setEnabled(True); self.statusBar.showMessage(message)
        if self.inference_thread and self.inference_thread.isFinished():
            self.inference_thread.deleteLater(); self.inference_thread = None

    def handle_inference_error(self, message): 
        self.run_test_button.setEnabled(True); self.statusBar.showMessage(message)
        if self.inference_thread and self.inference_thread.isFinished():
            self.inference_thread.deleteLater(); self.inference_thread = None

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
