library(readxl)
library(lmerTest)
library(dplyr)
library(tidyverse)
library(ggpubr)


recognition_raw <- read_excel('~/Downloads/multiple_cues.xlsx', sheet = 'recognition')
group_info <- read_excel('~/Downloads/multiple_cues.xlsx', sheet = 'group')
association_raw <- read_excel('~/Downloads/multiple_cues.xlsx', sheet = 'associative')

assign_cue_type <- function(subject_id, recognition_raw, group_info) {
  # Get the group and image set information for this subject
  subject_info <- group_info[group_info$subject == subject_id, ]
  
  # Create a mapping based on the group
  if (subject_info$group == 1) {
    mapping <- c("single_cue", "perceptual_cue", "semantic_cue", "single_cue")
  } else if (subject_info$group == 2) {
    mapping <- c("single_cue", "semantic_cue", "perceptual_cue", "single_cue")
  } else if (subject_info$group == 3) {
    mapping <- c("perceptual_cue", "single_cue", "single_cue", "semantic_cue")
  } else if (subject_info$group == 4) {
    mapping <- c("semantic_cue", "single_cue", "single_cue", "perceptual_cue")
  } else {
    return(NULL)  # Return NULL if group is not 1, 2, 3, or 4
  }
  
  # Filter data for this subject
  subject_data <- recognition_raw[recognition_raw$subject == subject_id, ]
  
  # Assign cue type
  subject_data$cue_type <- ifelse(is.na(subject_data$image_set) | subject_data$image_set == "na",
                                  "na",
                                  mapping[as.numeric(subject_data$image_set)])
  
  return(subject_data)
}
  



# Usage:
# result <- assign_cue_type("subject1", recognition_raw, group_info)

# To process all subjects:
all_subjects <- unique(recognition_raw$subject)
all_results <- lapply(all_subjects, assign_cue_type, recognition_raw, group_info)
final_result <- do.call(rbind, all_results)
test_info <- group_info[,c('subject','time')]

final_results_ratio<- final_result %>%
  na.omit()%>%
  group_by(subject,image_type, cue_type) %>%
  summarise(corrRatio = mean(response_corr)) %>%
  filter(image_type != 'other_lure') %>%
  pivot_wider(id_cols = c(subject, cue_type), names_from = image_type, values_from = corrRatio) %>%
  mutate(fa_semantic = 1-conceptual_lure, fa_perceptual = 1-perceptual_lure) 
final_results_ratio <- merge(final_results_ratio,test_info, by = 'subject')
final_results_ratio <- final_results_ratio %>%
  filter(!subject %in% c(2,8))

ggplot(aes(x = cue_type, y = short_target, color = time), data = final_results_ratio) + geom_boxplot(outlier.shape = NA) + geom_point(position = position_jitterdodge(), alpha=0.6) + ggtitle('hit_rate of target pic')

ggplot(aes(x = cue_type, y = fa_perceptual, color = time), data = final_results_ratio) + geom_boxplot(outlier.shape = NA) + geom_point(position = position_jitterdodge(), alpha=0.3) + ggtitle('fa_rate of perceptually similar pic')

ggplot(aes(x = cue_type, y = fa_semantic, color = time), data = final_results_ratio) + geom_boxplot(outlier.shape = NA) + geom_point(position = position_jitterdodge(), alpha=0.3) + ggtitle('fa_rate of semantically relevant pic')

ggbarplot(data = final_results_ratio, x = 'cue_type', y = 'short_target', color = 'time', add = c('jitter','mean_se'), position = position_dodge())

ggbarplot(data = final_results_ratio, x = 'cue_type', y = 'fa_perceptual', color = 'time', add = c('jitter','mean_se'), position = position_dodge())

ggbarplot(data = final_results_ratio, x = 'cue_type', y = 'fa_semantic', color = 'time', add = c('jitter','mean_se'), position = position_dodge())

final_results_df <- final_result %>%
  na.omit()%>%
  group_by(subject,image_type, cue_type) %>%
  summarise(corrRatio = mean(response_corr)) %>%
  filter(image_type != 'other_lure') %>%
  pivot_wider(id_cols = c(subject, image_type), names_from = cue_type, values_from = corrRatio) %>%
  mutate(perceptual_cue = case_when(image_type != 'short_target' ~ 1-perceptual_cue, image_type == 'short_target' ~ perceptual_cue), semantic_cue = case_when(image_type != 'short_target' ~ 1-semantic_cue, image_type == 'short_target' ~ semantic_cue), single_cue = case_when(image_type != 'short_target' ~ 1-single_cue, image_type == 'short_target' ~ single_cue)) %>%
  mutate(image_type = case_when(image_type == 'conceptual_lure' ~ 'fa_semantic', image_type == 'perceptual_lure' ~ 'fa_perceptual', image_type == 'short_target' ~ 'hit_target')) %>%
  mutate(df_perceptual_cue = perceptual_cue - single_cue, df_semantic_cue = semantic_cue - single_cue) 
final_results_df <- final_results_df[,c('subject','image_type', 'df_perceptual_cue', 'df_semantic_cue')]
final_results_df <- final_results_df %>%
  pivot_longer(cols = c('df_semantic_cue', 'df_perceptual_cue'), names_to = 'cue_comparison', values_to = 'score') %>%
  pivot_wider(id_cols = c(subject, cue_comparison), names_from = 'image_type', values_from = 'score')
final_results_df <- merge(final_results_df, test_info, by = 'subject')
final_results_df <- filter(final_results_df, !subject %in% c(2,8))
  
ggbarplot(final_results_df, x = 'cue_comparison', y = 'hit_target', position = position_dodge(), add = c('mean_se', 'jitter'), color = 'time') + geom_hline(yintercept=0, linetype="dashed", color = 'blue', size = 1)
                                                                                        

ggbarplot(final_results_df, x = 'cue_comparison', y = 'fa_semantic', position = position_dodge(), add = c('mean_se', 'jitter'), color = 'time') + geom_hline(yintercept=0, linetype="dashed", color = 'blue', size = 1)

ggbarplot(final_results_df, x = 'cue_comparison', y = 'fa_perceptual', position = position_dodge(), add = c('mean_se', 'jitter'), color = 'time') + geom_hline(yintercept=0, linetype="dashed", color = 'blue', size = 1)


final_results_dprime <- final_result %>%
  na.omit()%>%
  group_by(subject,image_type, cue_type) %>%
  summarise(corrRatio = mean(response_corr)) %>%
  filter(image_type != 'other_lure') %>%
  pivot_wider(id_cols = c(subject, cue_type), names_from = image_type, values_from = corrRatio) %>%
  mutate(fa_semantic = 1 - conceptual_lure, fa_perceptual = 1 - perceptual_lure) %>%
  mutate(dperceptual = qnorm(short_target) - qnorm(fa_perceptual))
final_results_dprime <- merge(final_results_dprime, test_info, by = 'subject')


short_target_data <- final_result[final_result$image_type == 'short_target', ]
merged_data <- merge(short_target_data, association_raw, 
                     by = "subject", 
                     all.x = TRUE)
merged_data$is_match <- merged_data$image == merged_data$target
matched_data <- merged_data[merged_data$is_match, ]

association_results <- matched_data %>%
  na.omit() %>%
  group_by(subject,cue_type) %>%
  summarise(categoryRatio = mean(category_corr), object_Ratio = mean(object_corr), recognitionRatio = mean(response_corr)) %>%
  pivot_wider(id_cols = subject, names_from = cue_type, values_from = c(categoryRatio, recognitionRatio))

association_by_category <- matched_data %>%
  na.omit() %>%
  filter(category_corr == 1) %>%
  group_by(subject,cue_type, category_corr) %>%
  summarise(objectRatio = mean(object_corr), recogRatio = mean(response_corr)) %>%
  pivot_wider(id_cols = subject, names_from = cue_type, values_from = objectRatio)

association_by_recog <- matched_data %>%
  na.omit() %>%
  group_by(subject, cue_type, response_corr) %>%
  summarise(categoryRatio = mean(category_corr), objectRatio = sum(object_corr)/sum(category_corr)) %>%
  filter(response_corr == 1)
