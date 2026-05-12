package model

import "time"

type Detection struct {
	ID          string       `json:"id" db:"id"`
	ImageURL    string       `json:"image_url" db:"image_url"`
	StorageKey  string       `json:"storage_key" db:"storage_key"`
	Label       string       `json:"label" db:"label"`
	Confidence  float64      `json:"confidence" db:"confidence"`
	Predictions []Prediction `json:"predictions"`
	CreatedAt   time.Time    `json:"created_at" db:"created_at"`
}

type Prediction struct {
	Rank       int     `json:"rank"`
	Label      string  `json:"label"`
	Confidence float64 `json:"confidence"`
}

type DetectURLRequest struct {
	URL  string `json:"url" binding:"required"`
	TopK int    `json:"top_k"`
}

type MLResponse struct {
	URL        string       `json:"url"`
	LabelUtama string       `json:"label_utama"`
	Confidence string       `json:"confidence"`
	Prediksi   []Prediction `json:"prediksi"`
}
