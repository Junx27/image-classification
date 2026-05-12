package handler

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"time"

	"github.com/gin-gonic/gin"
)

// POST /train
// Trigger training di ML service
func TriggerTraining(c *gin.Context) {
	var req struct {
		EpochsPhase1 int `json:"epochs_phase1"`
		EpochsPhase2 int `json:"epochs_phase2"`
	}
	// default values
	req.EpochsPhase1 = 10
	req.EpochsPhase2 = 10
	c.ShouldBindJSON(&req) // tidak wajib

	mlURL := getEnv("ML_SERVICE_URL", "http://localhost:8000")

	payload, _ := json.Marshal(map[string]interface{}{
		"epochs_phase1": req.EpochsPhase1,
		"epochs_phase2": req.EpochsPhase2,
	})

	httpReq, err := http.NewRequestWithContext(
		c.Request.Context(), "POST",
		mlURL+"/train",
		bytes.NewBuffer(payload),
	)
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}
	httpReq.Header.Set("Content-Type", "application/json")

	client := &http.Client{Timeout: 30 * time.Minute} // training bisa lama
	resp, err := client.Do(httpReq)
	if err != nil {
		c.JSON(http.StatusBadGateway, gin.H{"error": fmt.Sprintf("ML service error: %v", err)})
		return
	}
	defer resp.Body.Close()

	body, _ := io.ReadAll(resp.Body)
	var result map[string]interface{}
	json.Unmarshal(body, &result)

	if resp.StatusCode != http.StatusOK {
		c.JSON(resp.StatusCode, gin.H{"error": "training gagal", "detail": result})
		return
	}

	c.JSON(http.StatusOK, result)
}

// POST /model/reload
// Minta ML service reload model terbaru
func ReloadModel(c *gin.Context) {
	mlURL := getEnv("ML_SERVICE_URL", "http://localhost:8000")

	httpReq, err := http.NewRequestWithContext(
		c.Request.Context(), "POST",
		mlURL+"/model/reload", nil,
	)
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}

	client := &http.Client{Timeout: 60 * time.Second}
	resp, err := client.Do(httpReq)
	if err != nil {
		c.JSON(http.StatusBadGateway, gin.H{"error": fmt.Sprintf("ML service error: %v", err)})
		return
	}
	defer resp.Body.Close()

	var result map[string]interface{}
	json.NewDecoder(resp.Body).Decode(&result)
	c.JSON(resp.StatusCode, result)
}
