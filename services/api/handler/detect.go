package handler

import (
	"bytes"
	"context"
	"database/sql"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"strconv"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/google/uuid"
	"github.com/junx/recognition/api/model"
	"github.com/junx/recognition/api/storage"
)

func getEnv(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}

// POST /detect/url
func DetectFromURL(c *gin.Context) {
	var req model.DetectURLRequest
	if err := c.ShouldBindJSON(&req); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	if req.TopK == 0 {
		req.TopK = 3
	}

	ctx := c.Request.Context()

	// 1. Panggil ML service
	mlResult, err := callMLService(ctx, req.URL, req.TopK)
	if err != nil {
		c.JSON(http.StatusBadGateway, gin.H{"error": fmt.Sprintf("ML service error: %v", err)})
		return
	}

	// 2. Upload gambar ke MinIO
	objectKey := fmt.Sprintf("detections/%s.jpg", uuid.New().String())
	storageURL, err := storage.UploadFromURL(ctx, req.URL, objectKey)
	if err != nil {
		// Tidak fatal — lanjut tanpa storage
		storageURL = ""
		objectKey = ""
	}

	// 3. Parse confidence
	confStr := mlResult.Confidence
	if len(confStr) > 0 && confStr[len(confStr)-1] == '%' {
		confStr = confStr[:len(confStr)-1]
	}
	conf, _ := strconv.ParseFloat(confStr, 64)

	// 4. Simpan ke PostgreSQL
	predsJSON, _ := json.Marshal(mlResult.Prediksi)
	var id string
	err = storage.DB.QueryRowContext(ctx, `
		INSERT INTO detections (image_url, storage_key, label, confidence, predictions)
		VALUES ($1, $2, $3, $4, $5)
		RETURNING id
	`, req.URL, objectKey, mlResult.LabelUtama, conf, predsJSON).Scan(&id)
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": "gagal menyimpan hasil"})
		return
	}

	c.JSON(http.StatusOK, gin.H{
		"id":          id,
		"image_url":   req.URL,
		"storage_url": storageURL,
		"label":       mlResult.LabelUtama,
		"confidence":  mlResult.Confidence,
		"predictions": mlResult.Prediksi,
		"created_at":  time.Now(),
	})
}

// GET /detections
func ListDetections(c *gin.Context) {
	limit := 20
	if l := c.Query("limit"); l != "" {
		if v, err := strconv.Atoi(l); err == nil && v > 0 {
			limit = v
		}
	}

	label := c.Query("label")

	var rows *sql.Rows
	var err error

	if label != "" {
		rows, err = storage.DB.QueryContext(c.Request.Context(), `
			SELECT id, image_url, storage_key, label, confidence, predictions, created_at
			FROM detections WHERE label = $1
			ORDER BY created_at DESC LIMIT $2
		`, label, limit)
	} else {
		rows, err = storage.DB.QueryContext(c.Request.Context(), `
			SELECT id, image_url, storage_key, label, confidence, predictions, created_at
			FROM detections ORDER BY created_at DESC LIMIT $1
		`, limit)
	}

	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}
	defer rows.Close()

	var results []gin.H
	for rows.Next() {
		var (
			id, imageURL, storageKey, lbl string
			conf                          float64
			predsJSON                     []byte
			createdAt                     time.Time
		)
		if err := rows.Scan(&id, &imageURL, &storageKey, &lbl, &conf, &predsJSON, &createdAt); err != nil {
			continue
		}
		var preds []model.Prediction
		json.Unmarshal(predsJSON, &preds)

		results = append(results, gin.H{
			"id":          id,
			"image_url":   imageURL,
			"storage_key": storageKey,
			"label":       lbl,
			"confidence":  conf,
			"predictions": preds,
			"created_at":  createdAt,
		})
	}

	if results == nil {
		results = []gin.H{}
	}
	c.JSON(http.StatusOK, gin.H{"data": results, "total": len(results)})
}

// GET /detections/:id
func GetDetection(c *gin.Context) {
	id := c.Param("id")

	var (
		imageURL, storageKey, lbl string
		conf                      float64
		predsJSON                 []byte
		createdAt                 time.Time
	)

	err := storage.DB.QueryRowContext(c.Request.Context(), `
		SELECT image_url, storage_key, label, confidence, predictions, created_at
		FROM detections WHERE id = $1
	`, id).Scan(&imageURL, &storageKey, &lbl, &conf, &predsJSON, &createdAt)

	if err == sql.ErrNoRows {
		c.JSON(http.StatusNotFound, gin.H{"error": "tidak ditemukan"})
		return
	}
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}

	var preds []model.Prediction
	json.Unmarshal(predsJSON, &preds)

	c.JSON(http.StatusOK, gin.H{
		"id":          id,
		"image_url":   imageURL,
		"storage_key": storageKey,
		"label":       lbl,
		"confidence":  conf,
		"predictions": preds,
		"created_at":  createdAt,
	})
}

// DELETE /detections/:id
func DeleteDetection(c *gin.Context) {
	id := c.Param("id")
	ctx := c.Request.Context()

	var storageKey string
	err := storage.DB.QueryRowContext(ctx,
		"SELECT storage_key FROM detections WHERE id = $1", id,
	).Scan(&storageKey)

	if err == sql.ErrNoRows {
		c.JSON(http.StatusNotFound, gin.H{"error": "tidak ditemukan"})
		return
	}

	// Hapus dari MinIO jika ada
	if storageKey != "" {
		storage.DeleteObject(ctx, storageKey)
	}

	storage.DB.ExecContext(ctx, "DELETE FROM detections WHERE id = $1", id)
	c.JSON(http.StatusOK, gin.H{"message": "berhasil dihapus"})
}

func callMLService(ctx context.Context, imageURL string, topK int) (*model.MLResponse, error) {
	mlURL := getEnv("ML_SERVICE_URL", "http://localhost:8000")

	payload, _ := json.Marshal(map[string]interface{}{
		"url":   imageURL,
		"top_k": topK,
	})

	req, err := http.NewRequestWithContext(ctx, "POST", mlURL+"/detect",
		bytes.NewBuffer(payload))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")

	client := &http.Client{Timeout: 30 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("ML service returned %d: %s", resp.StatusCode, string(body))
	}

	var result model.MLResponse
	if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
		return nil, err
	}
	return &result, nil
}
