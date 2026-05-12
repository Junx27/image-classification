package handler

import (
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/google/uuid"
	"github.com/junx/recognition/api/storage"
)

var datasetDir = getDatasetDir()

func getDatasetDir() string {
	if d := os.Getenv("DATASET_DIR"); d != "" {
		return d
	}
	return "/app/dataset"
}

// POST /dataset/upload
// Body JSON: { "url": "https://...", "label": "kucing" }
func UploadDatasetFromURL(c *gin.Context) {
	var req struct {
		URL   string `json:"url" binding:"required"`
		Label string `json:"label" binding:"required"`
	}
	if err := c.ShouldBindJSON(&req); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	// Sanitasi label — hanya huruf, angka, underscore, strip
	label := sanitizeLabel(req.Label)
	if label == "" {
		c.JSON(http.StatusBadRequest, gin.H{"error": "label tidak valid"})
		return
	}

	ctx := c.Request.Context()

	// Download gambar dari URL
	client := &http.Client{Timeout: 15 * time.Second}
	httpReq, _ := http.NewRequestWithContext(ctx, "GET", req.URL, nil)
	httpReq.Header.Set("User-Agent", "Mozilla/5.0")
	resp, err := client.Do(httpReq)
	if err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("gagal download: %v", err)})
		return
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("URL mengembalikan status %d", resp.StatusCode)})
		return
	}

	data, err := io.ReadAll(io.LimitReader(resp.Body, 10<<20)) // max 10MB
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": "gagal membaca gambar"})
		return
	}

	// Validasi content type
	contentType := http.DetectContentType(data)
	if !strings.HasPrefix(contentType, "image/") {
		c.JSON(http.StatusBadRequest, gin.H{"error": "URL bukan gambar yang valid"})
		return
	}

	ext := ".jpg"
	if strings.Contains(contentType, "png") {
		ext = ".png"
	}

	// Buat folder dataset/label jika belum ada
	labelDir := filepath.Join(datasetDir, label)
	if err := os.MkdirAll(labelDir, 0755); err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": "gagal membuat folder"})
		return
	}

	// Simpan ke disk (untuk training)
	filename := uuid.New().String() + ext
	localPath := filepath.Join(labelDir, filename)
	if err := os.WriteFile(localPath, data, 0644); err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": "gagal menyimpan gambar"})
		return
	}

	// Upload ke MinIO (untuk backup & akses via URL)
	objectKey := fmt.Sprintf("dataset/%s/%s", label, filename)
	storageURL, err := storage.UploadBytes(ctx, data, objectKey, contentType)
	if err != nil {
		storageURL = "" // tidak fatal
	}

	// Catat ke DB
	var id string
	storage.DB.QueryRowContext(ctx, `
		INSERT INTO dataset_images (label, source_url, local_path, storage_key)
		VALUES ($1, $2, $3, $4) RETURNING id
	`, label, req.URL, localPath, objectKey).Scan(&id)

	// Hitung total gambar di kelas ini
	entries, _ := os.ReadDir(labelDir)
	total := len(entries)

	c.JSON(http.StatusCreated, gin.H{
		"id":          id,
		"label":       label,
		"source_url":  req.URL,
		"local_path":  localPath,
		"storage_url": storageURL,
		"total_in_class": total,
	})
}

// GET /dataset
// List semua kelas dan jumlah gambar
func ListDataset(c *gin.Context) {
	entries, err := os.ReadDir(datasetDir)
	if err != nil {
		c.JSON(http.StatusOK, gin.H{"classes": []gin.H{}, "total_classes": 0})
		return
	}

	var classes []gin.H
	totalImages := 0
	for _, e := range entries {
		if !e.IsDir() {
			continue
		}
		imgs, _ := os.ReadDir(filepath.Join(datasetDir, e.Name()))
		count := 0
		for _, img := range imgs {
			if !img.IsDir() {
				count++
			}
		}
		classes = append(classes, gin.H{
			"label": e.Name(),
			"count": count,
		})
		totalImages += count
	}

	if classes == nil {
		classes = []gin.H{}
	}

	c.JSON(http.StatusOK, gin.H{
		"classes":       classes,
		"total_classes": len(classes),
		"total_images":  totalImages,
	})
}

// GET /dataset/:label
// List gambar dalam satu kelas
func ListDatasetByLabel(c *gin.Context) {
	label := sanitizeLabel(c.Param("label"))
	labelDir := filepath.Join(datasetDir, label)

	entries, err := os.ReadDir(labelDir)
	if err != nil {
		c.JSON(http.StatusNotFound, gin.H{"error": "kelas tidak ditemukan"})
		return
	}

	var images []string
	for _, e := range entries {
		if !e.IsDir() {
			images = append(images, e.Name())
		}
	}

	if images == nil {
		images = []string{}
	}

	c.JSON(http.StatusOK, gin.H{
		"label":  label,
		"images": images,
		"count":  len(images),
	})
}

// DELETE /dataset/:label/:filename
func DeleteDatasetImage(c *gin.Context) {
	label    := sanitizeLabel(c.Param("label"))
	filename := filepath.Base(c.Param("filename")) // cegah path traversal

	localPath := filepath.Join(datasetDir, label, filename)
	if err := os.Remove(localPath); err != nil {
		c.JSON(http.StatusNotFound, gin.H{"error": "file tidak ditemukan"})
		return
	}

	// Hapus dari MinIO
	objectKey := fmt.Sprintf("dataset/%s/%s", label, filename)
	storage.DeleteObject(c.Request.Context(), objectKey)

	c.JSON(http.StatusOK, gin.H{"message": "gambar berhasil dihapus"})
}

func sanitizeLabel(s string) string {
	s = strings.ToLower(strings.TrimSpace(s))
	var b strings.Builder
	for _, r := range s {
		if (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') || r == '_' || r == '-' {
			b.WriteRune(r)
		} else if r == ' ' {
			b.WriteRune('_')
		}
	}
	return b.String()
}
