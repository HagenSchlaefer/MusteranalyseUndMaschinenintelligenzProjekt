#cnn.py
import numpy as np

class CNN_convolve:
    def __init__(self, core, matrix):
        self.core = core
        self.matrix = matrix
        self.coreDim_n = core.shape[0]
        self.coreCenter_a = self.coreDim_n/2 + 1
        self.step_s = 1

    def forward(self):
        
        rows_m, cols_m = self.matrix.shape
        rows_c, cols_c = self.core.shape
        for x in range(rows_m):
            for y in range(cols_m):
                for i in range(rows_c):
                    for j in range(cols_c):
                        self.output += self.matrix[x - i + self.coreCenter_a, y - j + self.coreCenter_a] * self.core[i, j]
        return self.output
                
#forschlag 1

import numpy as np

class CNNConvolve:
    def __init__(self, core, stride=1, padding='same', convolution=True):
        """
        core: 2D-Kernel (mit ungerader Höhe & Breite empfohlen)
        stride: Schrittweite (int)
        padding: 'same' (Zero-Padding) oder 'valid' (ohne Padding)
        convolution: True = mathematische Konvolution (Kernel wird geflippt),
                     False = Kreuzkorrelation
        """
        self.kernel = np.asarray(core, dtype=float)
        self.stride = int(stride)
        self.padding = padding
        self.convolution = bool(convolution)

        if self.kernel.ndim != 2:
            raise ValueError("Kernel muss 2D sein.")
        kh, kw = self.kernel.shape
        if kh % 2 == 0 or kw % 2 == 0:
            # Ungerade Dimensionen vereinfachen 'same'-Padding
            raise ValueError("Kernel-Höhe und -Breite sollten ungerade sein.")

        # Für mathematische Konvolution Kernel um 180° drehen
        if self.convolution:
            self.kernel = np.rot90(self.kernel, 2)

        self.kh, self.kw = self.kernel.shape
        self.pad_h = self.kh // 2
        self.pad_w = self.kw // 2

    def forward(self, matrix):
        x = np.asarray(matrix, dtype=float)
        if x.ndim != 2:
            raise ValueError("Eingabe muss eine 2D-Matrix sein.")

        # Padding vorbereiten
        if self.padding == 'same':
            x_padded = np.pad(x,
                              ((self.pad_h, self.pad_h),
                               (self.pad_w, self.pad_w)),
                              mode='constant', constant_values=0.0)
        elif self.padding == 'valid':
            x_padded = x
        else:
            raise ValueError("padding muss 'same' oder 'valid' sein.")

        H, W = x_padded.shape
        out_h = (H - self.kh) // self.stride + 1
        out_w = (W - self.kw) // self.stride + 1
        if out_h <= 0 or out_w <= 0:
            raise ValueError("Kernel größer als Eingabe (nach Padding).")

        out = np.zeros((out_h, out_w), dtype=float)

        oi = 0
        for i in range(0, H - self.kh + 1, self.stride):
            oj = 0
            for j in range(0, W - self.kw + 1, self.stride):
                window = x_padded[i:i+self.kh, j:j+self.kw]
                out[oi, oj] = np.sum(window * self.kernel)
                oj += 1
            oi += 1
        return out


#forschlag2 


import numpy as np

class CNN_convolve:
    def __init__(self, core, matrix, stride=1, padding='same', convolution=True):
        self.core = np.array(core, dtype=float)
        self.matrix = np.array(matrix, dtype=float)
        self.step_s = int(stride)
        self.padding = padding
        self.convolution = convolution

        # Kernel-Check
        if self.core.ndim != 2:
            raise ValueError("core muss 2D sein.")
        if self.core.shape[0] % 2 == 0 or self.core.shape[1] % 2 == 0:
            raise ValueError("core sollte ungerade Dimensionen haben.")

        if self.convolution:
            self.core = np.rot90(self.core, 2)  # Flip für Konvolution

        self.coreDim_n, self.coreDim_m = self.core.shape
        self.coreCenter_a = self.coreDim_n // 2
        self.coreCenter_b = self.coreDim_m // 2

        # Padding vorbereiten
        if self.padding == 'same':
            pad_a, pad_b = self.coreCenter_a, self.coreCenter_b
            self.input = np.pad(self.matrix,
                                ((pad_a, pad_a), (pad_b, pad_b)),
                                mode='constant', constant_values=0.0)
        elif self.padding == 'valid':
            self.input = self.matrix
        else:
            raise ValueError("padding muss 'same' oder 'valid' sein.")

    def forward(self):
        rows_m, cols_m = self.input.shape
        rows_c, cols_c = self.core.shape

        out_h = (rows_m - rows_c) // self.step_s + 1
        out_w = (cols_m - cols_c) // self.step_s + 1
        if out_h <= 0 or out_w <= 0:
            raise ValueError("Kernel größer als Eingabe (nach Padding).")

        output = np.zeros((out_h, out_w), dtype=float)

        oi = 0
        for x in range(0, rows_m - rows_c + 1, self.step_s):
            oj = 0
            for y in range(0, cols_m - cols_c + 1, self.step_s):
                acc = 0.0
                for i in range(rows_c):
                    for j in range(cols_c):
                        acc += self.input[x + i, y + j] * self.core[i, j]
                output[oi, oj] = acc
                oj += 1
            oi += 1

        return output


########################################################################################
                 #Test
########################################################################################

matrix =    [[1, 2, 3, 2.5],
            [2.0, 5.0, -1.0, 2.0],
            [-1.5, 2.7, 3.3, -0.8],
            [2.0, 5.0, -1.0, 2.0]]

core = [[0, -1,  0],
        [-1, 5, -1],
        [0, -1,  0]]

matrix_np = np.array(matrix)
core_np = np.array(core)

faltung = CNN_convolve(core_np, matrix_np)

print(faltung.forward())








