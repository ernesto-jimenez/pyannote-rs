use eyre::{bail, Result};
use ndarray::Array1;
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct EmbeddingManager {
    max_speakers: usize,
    /// Speaker centroids (updated as new embeddings are assigned)
    speakers: HashMap<usize, Array1<f32>>,
    /// Count of embeddings per speaker (for running average)
    counts: HashMap<usize, usize>,
    next_speaker_id: usize,
}

impl EmbeddingManager {
    pub fn new(max_speakers: usize) -> Self {
        Self {
            max_speakers,
            speakers: HashMap::new(),
            counts: HashMap::new(),
            next_speaker_id: 1,
        }
    }

    fn cosine_similarity(a: &Array1<f32>, b: &Array1<f32>) -> f32 {
        let dot_product = a.dot(b);
        let norm_a = a.dot(a).sqrt();
        let norm_b = b.dot(b).sqrt();
        dot_product / (norm_a * norm_b)
    }

    /// Update speaker centroid with running average
    fn update_centroid(&mut self, speaker_id: usize, new_embedding: &Array1<f32>) {
        if let Some(centroid) = self.speakers.get_mut(&speaker_id) {
            let n = *self.counts.get(&speaker_id).unwrap_or(&1) as f32;
            // Running average: new_centroid = (old * n + new) / (n + 1)
            *centroid = (centroid.clone() * n + new_embedding) / (n + 1.0);
            *self.counts.entry(speaker_id).or_insert(1) += 1;
        }
    }

    /// Search or create speaker
    pub fn search_speaker(&mut self, embedding: Vec<f32>, threshold: f32) -> Option<usize> {
        let embedding_array = Array1::from_vec(embedding);
        let mut best_speaker_id = None;
        let mut best_similarity = threshold;

        for (&speaker_id, speaker_embedding) in &self.speakers {
            let similarity = Self::cosine_similarity(&embedding_array, speaker_embedding);
            if similarity > best_similarity {
                best_speaker_id = Some(speaker_id);
                best_similarity = similarity;
            }
        }

        match best_speaker_id {
            Some(id) => {
                // Update centroid with new embedding (running average)
                self.update_centroid(id, &embedding_array);
                Some(id)
            }
            None if self.speakers.len() < self.max_speakers => {
                Some(self.add_speaker(embedding_array))
            }
            None => None,
        }
    }

    pub fn get_best_speaker_match(&mut self, embedding: Vec<f32>) -> Result<usize> {
        if self.speakers.is_empty() {
            bail!("no speakers")
        }
        let embedding_array = Array1::from_vec(embedding);
        let mut best_speaker_id = 0;
        let mut best_similarity = f32::MIN;

        for (&speaker_id, speaker_embedding) in &self.speakers {
            let similarity = Self::cosine_similarity(&embedding_array, speaker_embedding);
            if similarity > best_similarity {
                best_speaker_id = speaker_id;
                best_similarity = similarity;
            }
        }
        
        // Also update centroid when forced to match
        self.update_centroid(best_speaker_id, &embedding_array);
        
        Ok(best_speaker_id)
    }

    fn add_speaker(&mut self, embedding: Array1<f32>) -> usize {
        let speaker_id = self.next_speaker_id;
        self.speakers.insert(speaker_id, embedding);
        self.counts.insert(speaker_id, 1);
        self.next_speaker_id += 1;
        speaker_id
    }

    #[allow(unused)]
    pub fn get_all_speakers(&self) -> &HashMap<usize, Array1<f32>> {
        &self.speakers
    }
    
    /// Get the count of embeddings assigned to a speaker
    #[allow(unused)]
    pub fn get_speaker_count(&self, speaker_id: usize) -> usize {
        *self.counts.get(&speaker_id).unwrap_or(&0)
    }
}
