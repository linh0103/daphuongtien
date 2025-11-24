import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import pickle
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
from PIL import Image, ImageTk
import threading
from math import sqrt, atan2, pi

class CatImageSearchSystem:
    def __init__(self):
        self.feature_vectors = {}
        self.image_paths = []
        self.feature_size = None  # Lưu kích thước vector
        
    # ==================== TIỀN XỬ LÝ ẢNH ====================
    
    def bilinear_interpolate(self, image, new_size):
        """Resize ảnh"""
        if len(image.shape) == 3:
            return cv2.resize(image, new_size, interpolation=cv2.INTER_LINEAR)
        else:
            return cv2.resize(image, new_size, interpolation=cv2.INTER_LINEAR)
    
    def rgb_to_grayscale(self, image):
        """Chuyển RGB sang Grayscale"""
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        return image
    
    def histogram_equalization(self, image):
        """Cân bằng histogram"""
        return cv2.equalizeHist(image)
    
    def rgb_to_hsv_manual(self, image):
        """Chuyển RGB sang HSV"""
        return cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    
    # ==================== TRÍCH XUẤT ĐẶC TRƯNG ====================
    
    def compute_lbp_features(self, image):
        """Tính LBP features"""
        h, w = image.shape
        if h < 3 or w < 3:
            return np.zeros(64), np.zeros((h, w), dtype=np.uint8)  # Giảm bins
            
        lbp_image = np.zeros((h-2, w-2), dtype=np.uint8)
        
        for i in range(1, h-1):
            for j in range(1, w-1):
                center = image[i, j]
                binary_pattern = 0
                
                neighbors = [
                    (i-1, j-1), (i-1, j), (i-1, j+1),
                    (i, j+1), (i+1, j+1), (i+1, j),
                    (i+1, j-1), (i, j-1)
                ]
                
                for idx, (x, y) in enumerate(neighbors):
                    if image[x, y] >= center:
                        binary_pattern |= (1 << (7 - idx))
                
                lbp_image[i-1, j-1] = binary_pattern
        
        hist, _ = np.histogram(lbp_image.ravel(), bins=64, range=(0, 256))  # Giảm bins
        hist = hist.astype(np.float32)
        if hist.sum() > 0:
            hist /= hist.sum()
        
        return hist, lbp_image
    
    def compute_color_features(self, image, bins=6):  # Giảm bins
        """Tính color histogram"""
        hsv_image = self.rgb_to_hsv_manual(image)
        
        h_channel = hsv_image[:,:,0]
        s_channel = hsv_image[:,:,1] 
        v_channel = hsv_image[:,:,2]
        
        h_hist, _ = np.histogram(h_channel, bins=bins, range=(0, 180))
        s_hist, _ = np.histogram(s_channel, bins=bins, range=(0, 256))
        v_hist, _ = np.histogram(v_channel, bins=bins, range=(0, 256))
        
        h_hist = h_hist.astype(np.float32)
        s_hist = s_hist.astype(np.float32)
        v_hist = v_hist.astype(np.float32)
        
        if h_hist.sum() > 0:
            h_hist /= h_hist.sum()
        if s_hist.sum() > 0:
            s_hist /= s_hist.sum()
        if v_hist.sum() > 0:
            v_hist /= v_hist.sum()
        
        color_hist = np.concatenate([h_hist, s_hist, v_hist])
        return color_hist, h_hist, s_hist, v_hist
    
    def compute_hog_features_simple(self, image, cell_size=16, bin_size=4):  # Giảm bins
        """Tính HOG features"""
        h, w = image.shape
        
        grad_x = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=1)
        grad_y = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=1)
        
        magnitude = np.sqrt(grad_x**2 + grad_y**2)
        orientation = np.arctan2(grad_y, grad_x) * (180 / pi)
        orientation = np.where(orientation < 0, orientation + 180, orientation)
        
        cells_x = w // cell_size
        cells_y = h // cell_size
        hog_features = []
        
        for i in range(cells_y):
            for j in range(cells_x):
                y_start = i * cell_size
                y_end = (i + 1) * cell_size
                x_start = j * cell_size
                x_end = (j + 1) * cell_size
                
                cell_mag = magnitude[y_start:y_end, x_start:x_end]
                cell_ori = orientation[y_start:y_end, x_start:x_end]
                
                hist = np.zeros(bin_size)
                for mag, ori in zip(cell_mag.ravel(), cell_ori.ravel()):
                    bin_idx = int(ori / (180 / bin_size)) % bin_size
                    hist[bin_idx] += mag
                
                hog_features.extend(hist)
        
        hog_features = np.array(hog_features)
        norm = np.linalg.norm(hog_features)
        if norm > 0:
            hog_features = hog_features / norm
        
        return hog_features, magnitude, orientation
    
    def combine_features(self, lbp_feat, color_feat, hog_feat):
        """Kết hợp features và xác định kích thước"""
        lbp_norm = lbp_feat / (np.linalg.norm(lbp_feat) + 1e-7)
        color_norm = color_feat / (np.linalg.norm(color_feat) + 1e-7)
        hog_norm = hog_feat / (np.linalg.norm(hog_feat) + 1e-7)
        
        weights = [0.4, 0.3, 0.3]
        combined = np.concatenate([
            weights[0] * lbp_norm,
            weights[1] * color_norm,
            weights[2] * hog_norm
        ])
        
        # Lưu kích thước vector
        self.feature_size = len(combined)
        
        return combined
    
    def cosine_similarity_manual(self, vecA, vecB):
        """Cosine similarity - KIỂM TRA KÍCH THƯỚC"""
        if len(vecA) != len(vecB):
            print(f"LỖI: Vector A ({len(vecA)}) và Vector B ({len(vecB)}) không cùng kích thước!")
            return 0
            
        dot_product = np.dot(vecA, vecB)
        normA = sqrt(np.dot(vecA, vecA))
        normB = sqrt(np.dot(vecB, vecB))
        
        if normA == 0 or normB == 0:
            return 0
        return dot_product / (normA * normB)
    
    # ==================== TÌM KIẾM THEO MÔ TẢ - SỬA LỖI ====================
    
    def text_to_features(self, description):
        """Chuyển mô tả văn bản thành vector đặc trưng - DÙNG CÙNG KÍCH THƯỚC"""
        if self.feature_size is None:
            # Nếu chưa có feature_size, dùng kích thước mặc định
            default_size = 64 + 18 + 48  # LBP + Color + HOG
            feature_vector = np.zeros(default_size)
        else:
            # Dùng đúng kích thước với vector ảnh
            feature_vector = np.zeros(self.feature_size)
        
        description = description.lower()
        
        # Xác định vị trí các feature trong vector
        lbp_size = 64
        color_size = 18  # 6 bins * 3 channels
        hog_size = len(feature_vector) - lbp_size - color_size
        
        # Màu sắc từ mô tả
        if 'đen' in description:
            # Màu tối - giảm value
            feature_vector[lbp_size+12:lbp_size+18] = 0.8  # Value channel
        if 'trắng' in description:
            # Màu sáng - tăng value
            feature_vector[lbp_size+12:lbp_size+18] = 0.2  # Value channel
        if 'vàng' in description or 'cam' in description:
            # Màu ấm - hue trong khoảng vàng/cam
            feature_vector[lbp_size:lbp_size+4] = 0.6
        if 'xám' in description:
            # Độ bão hòa thấp
            feature_vector[lbp_size+6:lbp_size+9] = 0.3
        
        # Texture từ mô tả
        if 'mượt' in description or 'mịn' in description:
            # Texture mượt - LBP pattern đều
            feature_vector[0:30] = 0.7
        if 'xù' in description or 'thô' in description:
            # Texture xù - LBP pattern phức tạp
            feature_vector[30:64] = 0.6
        
        # Hình dạng từ mô tả
        if 'mập' in description or 'tròn' in description:
            # Hình dạng tròn
            feature_vector[lbp_size+color_size:lbp_size+color_size+20] = 0.5
        if 'gầy' in description or 'dài' in description:
            # Hình dạng dài
            feature_vector[lbp_size+color_size+20:lbp_size+color_size+40] = 0.5
        
        # Chuẩn hóa vector
        norm = np.linalg.norm(feature_vector)
        if norm > 0:
            feature_vector = feature_vector / norm
        
        return feature_vector
    
    def search_by_description(self, description, top_k=6):
        """Tìm kiếm theo mô tả văn bản"""
        query_vector = self.text_to_features(description)
        print(f"Vector mô tả kích thước: {len(query_vector)}")
        
        if len(self.feature_vectors) == 0:
            return None
        
        # Kiểm tra kích thước vector đầu tiên trong database
        first_feature = next(iter(self.feature_vectors.values()))
        print(f"Vector ảnh kích thước: {len(first_feature)}")
        
        if len(query_vector) != len(first_feature):
            print(f"CẢNH BÁO: Vector mô tả ({len(query_vector)}) khác vector ảnh ({len(first_feature)})")
            # Tự động điều chỉnh kích thước
            if len(query_vector) > len(first_feature):
                query_vector = query_vector[:len(first_feature)]
            else:
                query_vector = np.pad(query_vector, (0, len(first_feature) - len(query_vector)))
        
        similarities = []
        for img_path, features in self.feature_vectors.items():
            similarity = self.cosine_similarity_manual(query_vector, features)
            similarities.append((img_path, similarity))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        results = []
        for img_path, similarity in similarities[:top_k]:
            if similarity > 0.1:  # Ngưỡng tối thiểu
                results.append((img_path, similarity))
        
        return {
            'query_type': 'text',
            'query_text': description,
            'results': results[:top_k]
        }
    
    # ==================== QUẢN LÝ DATABASE ====================
    
    def extract_all_features(self, image_path, target_size=(64, 64)):
        """Trích xuất tất cả đặc trưng"""
        try:
            original_image = cv2.imread(image_path)
            if original_image is None:
                return None
            
            original_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
            
            # TIỀN XỬ LÝ
            resized_color = self.bilinear_interpolate(original_image, target_size)
            gray_image = self.rgb_to_grayscale(resized_color)
            equalized_image = self.histogram_equalization(gray_image)
            
            # TRÍCH XUẤT FEATURES
            lbp_hist, lbp_image = self.compute_lbp_features(equalized_image)
            color_hist, h_hist, s_hist, v_hist = self.compute_color_features(resized_color)
            hog_features, magnitude, orientation = self.compute_hog_features_simple(equalized_image)
            
            # KẾT HỢP
            combined_features = self.combine_features(lbp_hist, color_hist, hog_features)
            
            print(f"Vector đặc trưng kích thước: {len(combined_features)}")
            
            return {
                'features': combined_features,
                'lbp_image': lbp_image,
                'processed_image': equalized_image,
                'color_image': resized_color,
                'lbp_hist': lbp_hist,
                'color_hist': color_hist,
                'h_hist': h_hist,
                's_hist': s_hist,
                'v_hist': v_hist,
                'hog_features': hog_features,
                'gradient_magnitude': magnitude,
                'gradient_orientation': orientation
            }
            
        except Exception as e:
            print(f"Lỗi extract_all_features: {e}")
            return None
    
    def build_feature_database(self, dataset_path):
        """Xây dựng CSDL"""
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.JPEG', '.PNG', '.BMP']
        image_files = []
        
        for file in os.listdir(dataset_path):
            file_path = os.path.join(dataset_path, file)
            if os.path.isfile(file_path) and any(file.lower().endswith(ext) for ext in image_extensions):
                image_files.append(file_path)
        
        if len(image_files) == 0:
            return 0
        
        successful_count = 0
        for i, image_path in enumerate(image_files):
            try:
                features_data = self.extract_all_features(image_path)
                if features_data is not None:
                    self.feature_vectors[image_path] = features_data['features']
                    self.image_paths.append(image_path)
                    successful_count += 1
                    print(f"Đã xử lý {successful_count}/ {len(image_files)} ảnh")
            except Exception as e:
                print(f"Lỗi xử lý {image_path}: {e}")
                continue
        
        if successful_count > 0:
            with open('cat_feature_database.pkl', 'wb') as f:
                pickle.dump({
                    'feature_vectors': self.feature_vectors,
                    'image_paths': self.image_paths,
                    'feature_size': self.feature_size
                }, f)
            print(f"Đã lưu CSDL với {successful_count} ảnh, kích thước vector: {self.feature_size}")
        
        return successful_count
    
    def load_feature_database(self):
        """Tải CSDL"""
        try:
            with open('cat_feature_database.pkl', 'rb') as f:
                data = pickle.load(f)
                self.feature_vectors = data['feature_vectors']
                self.image_paths = data['image_paths']
                self.feature_size = data.get('feature_size', None)
            print(f"Đã tải CSDL với {len(self.feature_vectors)} ảnh, kích thước vector: {self.feature_size}")
            return True
        except Exception as e:
            print(f"Lỗi tải CSDL: {e}")
            return False
    
    def search_similar_images(self, query_image_path, top_k=6):
        """Tìm kiếm ảnh tương tự"""
        if not os.path.exists(query_image_path):
            return None
        
        query_features_data = self.extract_all_features(query_image_path)
        if query_features_data is None:
            return None
        
        query_vector = query_features_data['features']
        
        if len(self.feature_vectors) == 0:
            return None
        
        similarities = []
        for img_path, features in self.feature_vectors.items():
            similarity = self.cosine_similarity_manual(query_vector, features)
            similarities.append((img_path, similarity))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        results = []
        for img_path, similarity in similarities[:top_k + 5]:
            if img_path != query_image_path and similarity > 0.1:
                results.append((img_path, similarity))
            if len(results) >= top_k:
                break
        
        return {
            'query_type': 'image',
            'query_features': query_features_data,
            'results': results[:top_k]
        }

class CatSearchGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Hệ Thống Tìm Kiếm Ảnh Mèo - Fixed Version")
        self.root.geometry("1300x800")
        self.root.configure(bg='#f0f0f0')
        
        self.search_system = CatImageSearchSystem()
        self.dataset_path = r"D:\DaPTien\BTL_DPT\dataset_lbp\train\all"
        self.query_image_path = None
        self.current_results = None
        
        self.setup_gui()
    
    def setup_gui(self):
        # Header
        header_frame = tk.Frame(self.root, bg='#2c3e50', height=70)
        header_frame.pack(fill=tk.X, padx=10, pady=5)
        header_frame.pack_propagate(False)
        
        title_label = tk.Label(header_frame, 
                              text="🐱 HỆ THỐNG TÌM KIẾM ẢNH MÈO - ĐÃ SỬA LỖI", 
                              font=('Arial', 14, 'bold'), 
                              fg='white', bg='#2c3e50')
        title_label.pack(expand=True)
        
        subtitle_label = tk.Label(header_frame,
                                 text="Vector đồng nhất - Tìm kiếm ảnh và mô tả hoạt động độc lập",
                                 font=('Arial', 10),
                                 fg='#ecf0f1', bg='#2c3e50')
        subtitle_label.pack()
        
        # Main container
        main_container = tk.Frame(self.root, bg='#f0f0f0')
        main_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        # Left panel - Controls
        left_panel = tk.Frame(main_container, bg='#ecf0f1', width=300)
        left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 5))
        left_panel.pack_propagate(False)
        
        # Right panel - Results
        self.right_panel = tk.Frame(main_container, bg='white')
        self.right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        self.setup_control_panel(left_panel)
        self.setup_results_panel()
    
    def setup_control_panel(self, parent):
        control_frame = tk.Frame(parent, bg='#ecf0f1')
        control_frame.pack(fill=tk.X, padx=10, pady=10)
        
        # Database section
        tk.Label(control_frame, text="QUẢN LÝ CSDL", font=('Arial', 11, 'bold'), 
                bg='#ecf0f1').pack(anchor=tk.W, pady=(0, 8))
        
        db_frame = tk.Frame(control_frame, bg='#ecf0f1')
        db_frame.pack(fill=tk.X, pady=3)
        
        tk.Button(db_frame, text="🏗️ Xây Dựng CSDL", 
                 command=self.build_database,
                 bg='#3498db', fg='white', font=('Arial', 10),
                 width=20, height=1).pack(fill=tk.X, pady=2)
        
        tk.Button(db_frame, text="📂 Tải CSDL", 
                 command=self.load_database,
                 bg='#27ae60', fg='white', font=('Arial', 10),
                 width=20, height=1).pack(fill=tk.X, pady=2)
        
        self.db_info_label = tk.Label(db_frame, text="Chưa tải CSDL", 
                                     font=('Arial', 9), bg='#ecf0f1', fg='#e74c3c')
        self.db_info_label.pack(pady=3)
        
        # Tìm kiếm bằng ảnh
        tk.Label(control_frame, text="TÌM KIẾM BẰNG ẢNH", font=('Arial', 11, 'bold'), 
                bg='#ecf0f1').pack(anchor=tk.W, pady=(15, 8))
        
        search_img_frame = tk.Frame(control_frame, bg='#ecf0f1')
        search_img_frame.pack(fill=tk.X, pady=3)
        
        tk.Button(search_img_frame, text="🖼️ Chọn Ảnh Truy Vấn", 
                 command=self.select_query_image,
                 bg='#e74c3c', fg='white', font=('Arial', 10),
                 width=20, height=1).pack(fill=tk.X, pady=2)
        
        # Query preview
        self.query_preview_frame = tk.Frame(search_img_frame, bg='#bdc3c7', height=100)
        self.query_preview_frame.pack(fill=tk.X, pady=5)
        self.query_preview_frame.pack_propagate(False)
        
        self.query_image_label = tk.Label(self.query_preview_frame, text="Chưa chọn ảnh", 
                                         bg='#bdc3c7', fg='#2c3e50', font=('Arial', 8))
        self.query_image_label.pack(expand=True)
        
        # Tìm kiếm bằng mô tả
        tk.Label(control_frame, text="TÌM KIẾM BẰNG MÔ TẢ", font=('Arial', 11, 'bold'), 
                bg='#ecf0f1').pack(anchor=tk.W, pady=(15, 8))
        
        search_text_frame = tk.Frame(control_frame, bg='#ecf0f1')
        search_text_frame.pack(fill=tk.X, pady=3)
        
        # Text input for description
        tk.Label(search_text_frame, text="Mô tả hình ảnh:", font=('Arial', 9), 
                bg='#ecf0f1').pack(anchor=tk.W)
        
        self.description_text = scrolledtext.ScrolledText(search_text_frame, height=4, 
                                                         font=('Arial', 9), wrap=tk.WORD)
        self.description_text.pack(fill=tk.X, pady=3)
        
        # Insert example text
        example_text = """Ví dụ: 
- mèo lông trắng, mượt
- mèo đen, mập 
- mèo vàng, lông xù
- mèo xám, thon gầy"""
        self.description_text.insert('1.0', example_text)
        
        tk.Button(search_text_frame, text="🔤 Tìm Theo Mô Tả", 
                 command=self.search_by_description,
                 bg='#9b59b6', fg='white', font=('Arial', 10),
                 width=20, height=1).pack(fill=tk.X, pady=5)
        
        # Common search parameters
        param_frame = tk.Frame(control_frame, bg='#ecf0f1')
        param_frame.pack(fill=tk.X, pady=3)
        
        tk.Label(param_frame, text="Số kết quả:", font=('Arial', 9), 
                bg='#ecf0f1').pack(anchor=tk.W)
        
        self.top_k_var = tk.StringVar(value="6")
        top_k_spinbox = tk.Spinbox(param_frame, from_=1, to=12, textvariable=self.top_k_var,
                                  width=8, font=('Arial', 9))
        top_k_spinbox.pack(fill=tk.X, pady=2)
        
        # Search by image button
        self.search_image_button = tk.Button(control_frame, text="🔍 TÌM KIẾM BẰNG ẢNH", 
                                      command=self.start_image_search,
                                      bg='#e67e22', fg='white', 
                                      font=('Arial', 11, 'bold'),
                                      width=20, height=1, state=tk.DISABLED)
        self.search_image_button.pack(fill=tk.X, pady=8)
        
        # Progress and status
        self.progress = ttk.Progressbar(parent, mode='indeterminate')
        self.progress.pack(fill=tk.X, padx=10, pady=5)
        
        self.status_label = tk.Label(parent, text="Sẵn sàng", 
                                    font=('Arial', 9), bg='#ecf0f1', fg='#27ae60')
        self.status_label.pack(pady=3)
    
    def setup_results_panel(self):
        for widget in self.right_panel.winfo_children():
            widget.destroy()
        
        self.notebook = ttk.Notebook(self.right_panel)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        # Results tab
        self.results_tab = tk.Frame(self.notebook, bg='white')
        self.notebook.add(self.results_tab, text="KẾT QUẢ TÌM KIẾM")
        
        # Features tab
        self.features_tab = tk.Frame(self.notebook, bg='white')
        self.notebook.add(self.features_tab, text="ĐẶC TRƯNG CHI TIẾT")
        
        self.show_welcome_message()
    
    def show_welcome_message(self):
        welcome_frame = tk.Frame(self.results_tab, bg='white')
        welcome_frame.pack(expand=True, fill=tk.BOTH)
        
        welcome_text = """HỆ THỐNG TÌM KIẾM ẢNH MÈO - ĐÃ SỬA LỖI

🎯 TÍNH NĂNG:

1. 🔍 TÌM KIẾM BẰNG ẢNH
   - Chọn ảnh mèo để tìm ảnh tương tự

2. 🔤 TÌM KIẾM BẰNG MÔ TẢ  
   - Nhập mô tả: "mèo trắng mượt", "mèo đen mập",...

3. 📊 HIỂN THỊ ĐẶC TRƯNG CHI TIẾT
   - Xem LBP, Color Histogram, HOG features

🔧 ĐÃ SỬA LỖI:
• Vector đặc trưng đồng nhất kích thước
• Tìm kiếm ảnh và mô tả hoạt động độc lập
• Tự động điều chỉnh kích thước vector

📝 VÍ DỤ MÔ TẢ:
• mèo lông trắng, mượt
• mèo đen, mập, lông xù 
• mèo vàng cam, thon gầy
• mèo xám, lông mịn"""
        
        welcome_label = tk.Label(welcome_frame, text=welcome_text,
                               font=('Arial', 11), bg='white', fg='#7f8c8d',
                               justify=tk.LEFT)
        welcome_label.pack(expand=True, padx=20, pady=20)
    
    def update_status(self, message, is_error=False):
        self.status_label.config(text=message, 
                               fg='#e74c3c' if is_error else '#27ae60')
        self.root.update()
    
    def build_database(self):
        if not os.path.exists(self.dataset_path):
            self.dataset_path = filedialog.askdirectory(title="Chọn thư mục ảnh mèo")
            if not self.dataset_path:
                return
        
        def build_thread():
            self.progress.start()
            self.update_status("Đang xây dựng CSDL...")
            
            start_time = time.time()
            count = self.search_system.build_feature_database(self.dataset_path)
            end_time = time.time()
            
            self.progress.stop()
            
            if count > 0:
                self.update_status(f"✅ Đã xây dựng {count} ảnh - {end_time-start_time:.1f}s")
                self.update_database_info()
            else:
                self.update_status("❌ Không có ảnh nào được xử lý", True)
        
        threading.Thread(target=build_thread, daemon=True).start()
    
    def load_database(self):
        self.update_status("Đang tải CSDL...")
        if self.search_system.load_feature_database():
            self.update_database_info()
            self.update_status("✅ CSDL đã tải thành công")
        else:
            self.update_status("❌ Chưa có CSDL", True)
    
    def update_database_info(self):
        count = len(self.search_system.feature_vectors)
        if count > 0:
            self.db_info_label.config(text=f"✅ {count} ảnh", fg='#27ae60')
            self.search_image_button.config(state=tk.NORMAL)
        else:
            self.db_info_label.config(text="❌ Chưa tải", fg='#e74c3c')
            self.search_image_button.config(state=tk.DISABLED)
    
    def select_query_image(self):
        file_path = filedialog.askopenfilename(
            title="Chọn ảnh mèo",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
        )
        
        if file_path:
            self.query_image_path = file_path
            self.display_query_image(file_path)
    
    def display_query_image(self, image_path):
        try:
            image = Image.open(image_path)
            image.thumbnail((150, 100), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(image)
            
            for widget in self.query_preview_frame.winfo_children():
                widget.destroy()
            
            image_label = tk.Label(self.query_preview_frame, image=photo, bg='#bdc3c7')
            image_label.image = photo
            image_label.pack(expand=True)
            
        except:
            pass
    
    def start_image_search(self):
        if not self.query_image_path:
            messagebox.showwarning("Cảnh báo", "Vui lòng chọn ảnh truy vấn!")
            return
            
        if not self.search_system.feature_vectors:
            messagebox.showwarning("Cảnh báo", "Vui lòng tải CSDL trước!")
            return
        
        def search_thread():
            self.progress.start()
            self.update_status("Đang tìm kiếm...")
            
            start_time = time.time()
            top_k = int(self.top_k_var.get())
            results = self.search_system.search_similar_images(self.query_image_path, top_k)
            end_time = time.time()
            
            self.progress.stop()
            
            if results and results['results']:
                self.current_results = results
                self.display_search_results(results)
                self.update_status(f"✅ Tìm thấy {len(results['results'])} ảnh - {end_time-start_time:.1f}s")
            else:
                self.update_status("❌ Không tìm thấy kết quả", True)
        
        threading.Thread(target=search_thread, daemon=True).start()
    
    def search_by_description(self):
        if not self.search_system.feature_vectors:
            messagebox.showwarning("Cảnh báo", "Vui lòng tải CSDL trước!")
            return
        
        description = self.description_text.get('1.0', 'end-1c').strip()
        if not description or description.startswith("Ví dụ:"):
            messagebox.showwarning("Cảnh báo", "Vui lòng nhập mô tả!")
            return
        
        def search_thread():
            self.progress.start()
            self.update_status("Đang tìm kiếm theo mô tả...")
            
            start_time = time.time()
            top_k = int(self.top_k_var.get())
            results = self.search_system.search_by_description(description, top_k)
            end_time = time.time()
            
            self.progress.stop()
            
            if results and results['results']:
                self.current_results = results
                self.display_search_results(results)
                self.update_status(f"✅ Tìm thấy {len(results['results'])} ảnh - {end_time-start_time:.1f}s")
            else:
                self.update_status("❌ Không tìm thấy kết quả", True)
        
        threading.Thread(target=search_thread, daemon=True).start()
    
    def display_search_results(self, search_results):
        for widget in self.results_tab.winfo_children():
            widget.destroy()
        
        results = search_results['results']
        
        # Main container với scrollbar
        main_container = tk.Frame(self.results_tab, bg='white')
        main_container.pack(fill=tk.BOTH, expand=True)
        
        # Tạo canvas và scrollbar
        canvas = tk.Canvas(main_container, bg='white')
        scrollbar = ttk.Scrollbar(main_container, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg='white')
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        # Query info
        query_frame = tk.Frame(scrollable_frame, bg='white')
        query_frame.pack(fill=tk.X, pady=5, padx=10)
        
        if search_results['query_type'] == 'image':
            tk.Label(query_frame, text="ẢNH TÌM KIẾM", font=('Arial', 12, 'bold'), 
                    bg='white').pack(anchor=tk.W)
            
            try:
                query_image = Image.open(self.query_image_path)
                query_image.thumbnail((200, 150), Image.Resampling.LANCZOS)
                query_photo = ImageTk.PhotoImage(query_image)
                
                query_label = tk.Label(query_frame, image=query_photo, bg='white')
                query_label.image = query_photo
                query_label.pack(pady=5)
                
                # Show feature analysis button
                tk.Button(query_frame, text="📊 PHÂN TÍCH ĐẶC TRƯNG ẢNH NÀY", 
                         command=self.show_feature_analysis,
                         bg='#3498db', fg='white', font=('Arial', 10)).pack(pady=5)
                
            except:
                pass
        else:
            tk.Label(query_frame, text=f"TÌM KIẾM THEO MÔ TẢ: \"{search_results['query_text']}\"", 
                    font=('Arial', 12, 'bold'), bg='white').pack(anchor=tk.W)
        
        # Results title
        results_title_frame = tk.Frame(scrollable_frame, bg='white')
        results_title_frame.pack(fill=tk.X, pady=(15, 5), padx=10)
        
        tk.Label(results_title_frame, text=f"KẾT QUẢ ({len(results)} ẢNH)", 
                font=('Arial', 12, 'bold'), bg='white').pack(anchor=tk.W)
        
        # Results grid
        results_grid = tk.Frame(scrollable_frame, bg='white')
        results_grid.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Display results in grid
        row, col, max_cols = 0, 0, 3
        
        for i, (result_path, similarity) in enumerate(results):
            try:
                result_image = Image.open(result_path)
                result_image.thumbnail((120, 90), Image.Resampling.LANCZOS)
                result_photo = ImageTk.PhotoImage(result_image)
                
                result_frame = tk.Frame(results_grid, bg='white', relief=tk.RAISED, bd=1)
                result_frame.grid(row=row, column=col, padx=8, pady=8, sticky='nw')
                
                img_label = tk.Label(result_frame, image=result_photo, bg='white')
                img_label.image = result_photo
                img_label.pack(pady=3)
                
                # Hiển thị tên file ngắn gọn
                filename = os.path.basename(result_path)
                if len(filename) > 20:
                    filename = filename[:17] + "..."
                    
                info_text = f"#{i+1} - {filename}\nĐộ tương đồng: {similarity:.3f}"
                info_label = tk.Label(result_frame, text=info_text, 
                                    font=('Arial', 8), bg='white', justify=tk.CENTER)
                info_label.pack(pady=2)
                
                col += 1
                if col >= max_cols:
                    col = 0
                    row += 1
                    
            except Exception as e:
                print(f"Lỗi hiển thị ảnh {result_path}: {e}")
                continue
        
        # Configure grid columns to be equal width
        for i in range(max_cols):
            results_grid.columnconfigure(i, weight=1)
        
        # Pack canvas và scrollbar
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Thêm mouse wheel scrolling
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        
        canvas.bind("<MouseWheel>", _on_mousewheel)
        scrollable_frame.bind("<MouseWheel>", _on_mousewheel)
        
        # Update features tab
        if search_results['query_type'] == 'image' and 'query_features' in search_results:
            self.update_features_tab(search_results['query_features'])
    
    def update_features_tab(self, query_features):
        """Cập nhật tab đặc trưng"""
        for widget in self.features_tab.winfo_children():
            widget.destroy()
        
        # Main container với scrollbar
        main_container = tk.Frame(self.features_tab, bg='white')
        main_container.pack(fill=tk.BOTH, expand=True)
        
        canvas = tk.Canvas(main_container, bg='white')
        scrollbar = ttk.Scrollbar(main_container, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg='white')
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        # Feature information
        feature_info = f"""
THÔNG TIN ĐẶC TRƯNG CHI TIẾT:

TỔNG SỐ ĐẶC TRƯNG: {len(query_features['features'])} chiều

CHI TIẾT TỪNG THÀNH PHẦN:

🎨 LBP FEATURES (Kết cấu lông):
• Số chiều: {len(query_features['lbp_hist'])}
• Phương pháp: Local Binary Pattern

🌈 COLOR FEATURES (Màu sắc):
• Tổng chiều: {len(query_features['color_hist'])}
• Hue (Màu): {len(query_features['h_hist'])} bins
• Saturation (Độ bão hòa): {len(query_features['s_hist'])} bins  
• Value (Độ sáng): {len(query_features['v_hist'])} bins

📐 HOG FEATURES (Hình dạng):
• Số chiều: {len(query_features['hog_features'])}

⚖️ TRỌNG SỐ KẾT HỢP:
• LBP (Texture): 40%
• Color Histogram: 30%
• HOG (Shape): 30%
    """
        
        info_label = tk.Label(scrollable_frame, text=feature_info, font=('Arial', 10), 
                             bg='white', justify=tk.LEFT)
        info_label.pack(anchor=tk.W, pady=10, padx=20)
        
        # Show detailed feature plots button
        if self.query_image_path:
            button_frame = tk.Frame(scrollable_frame, bg='white')
            button_frame.pack(fill=tk.X, pady=10, padx=20)
            
            tk.Button(button_frame, text="📊 HIỂN THỊ BIỂU ĐỒ ĐẶC TRƯNG CHI TIẾT", 
                     command=lambda: self.show_detailed_feature_plots(query_features),
                     bg='#3498db', fg='white', font=('Arial', 11, 'bold')).pack(pady=10)
        
        # Pack canvas và scrollbar
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Thêm mouse wheel scrolling
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        
        canvas.bind("<MouseWheel>", _on_mousewheel)
        scrollable_frame.bind("<MouseWheel>", _on_mousewheel)
    
    def show_feature_analysis(self):
        if self.current_results and self.current_results['query_type'] == 'image':
            self.show_detailed_feature_plots(self.current_results['query_features'])
    
    def show_detailed_feature_plots(self, query_features):
        """Hiển thị biểu đồ đặc trưng chi tiết"""
        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        fig.suptitle('PHÂN TÍCH ĐẶC TRƯNG ẢNH MÈO CHI TIẾT', fontsize=16, fontweight='bold')
        
        # 1. Ảnh gốc
        if self.query_image_path:
            query_original = cv2.imread(self.query_image_path)
            query_original = cv2.cvtColor(query_original, cv2.COLOR_BGR2RGB)
            axes[0,0].imshow(query_original)
            axes[0,0].set_title('Ảnh Gốc')
            axes[0,0].axis('off')
        
        # 2. Ảnh LBP
        axes[0,1].imshow(query_features['lbp_image'], cmap='gray')
        axes[0,1].set_title('LBP Image - Kết cấu lông')
        axes[0,1].axis('off')
        
        # 3. Histogram LBP
        axes[0,2].bar(range(len(query_features['lbp_hist'])), query_features['lbp_hist'], color='blue', alpha=0.7)
        axes[0,2].set_title('LBP Histogram')
        axes[0,2].set_xlabel('LBP Pattern')
        axes[0,2].set_ylabel('Tần suất')
        
        # 4. Color Histogram chi tiết
        x = range(len(query_features['color_hist']))
        bins = len(query_features['h_hist'])
        colors = ['red'] * bins + ['green'] * bins + ['blue'] * bins
        axes[1,0].bar(x, query_features['color_hist'], color=colors, alpha=0.7)
        axes[1,0].set_title('Color Histogram HSV')
        axes[1,0].set_xlabel('Bin')
        axes[1,0].set_ylabel('Tần suất')
        
        # 5. HOG Features
        hog_features = query_features['hog_features']
        axes[1,1].bar(range(min(20, len(hog_features))), hog_features[:20], color='purple', alpha=0.7)
        axes[1,1].set_title('HOG Features (20 bins đầu)')
        axes[1,1].set_xlabel('HOG Bin')
        axes[1,1].set_ylabel('Giá trị')
        
        # 6. Feature weights
        features = ['LBP\nKết cấu', 'Color\nMàu sắc', 'HOG\nHình dạng']
        weights = [0.4, 0.3, 0.3]
        colors = ['blue', 'red', 'purple']
        axes[1,2].bar(features, weights, color=colors, alpha=0.7)
        axes[1,2].set_title('Trọng số đặc trưng')
        axes[1,2].set_ylabel('Trọng số')
        axes[1,2].set_ylim(0, 0.5)
        
        plt.tight_layout()
        plt.show()

def main():
    root = tk.Tk()
    app = CatSearchGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()