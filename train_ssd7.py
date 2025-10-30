#!/usr/bin/env python3
import os
from math import ceil

import numpy as np
import tensorflow as tf
from models.keras_ssd7 import build_model
from keras_loss_function.keras_ssd_loss import SSDLoss
from ssd_encoder_decoder.ssd_input_encoder import SSDInputEncoder
from data_generator.object_detection_2d_data_generator import DataGenerator
from data_generator.data_augmentation_chain_constant_input_size import DataAugmentationConstantInputSize


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(base_dir)
    print(f"CWD: {os.getcwd()}")

    # Model parameters
    img_height = 300
    img_width = 480
    img_channels = 3
    intensity_mean = 127.5
    intensity_range = 127.5
    n_classes = 5
    scales = [0.08, 0.16, 0.32, 0.64, 0.96]
    aspect_ratios = [0.5, 1.0, 2.0]
    two_boxes_for_ar1 = True
    steps = None
    offsets = None
    clip_boxes = False
    variances = [1.0, 1.0, 1.0, 1.0]
    normalize_coords = True

    tf.keras.backend.clear_session()
    model = build_model(image_size=(img_height, img_width, img_channels),
                        n_classes=n_classes,
                        mode='training',
                        l2_regularization=0.0005,
                        scales=scales,
                        aspect_ratios_global=aspect_ratios,
                        aspect_ratios_per_layer=None,
                        two_boxes_for_ar1=two_boxes_for_ar1,
                        steps=steps,
                        offsets=offsets,
                        clip_boxes=clip_boxes,
                        variances=variances,
                        normalize_coords=normalize_coords,
                        subtract_mean=intensity_mean,
                        divide_by_stddev=intensity_range)

    # Optional weights
    weights_path = os.path.join(base_dir, 'ssd7_weights.h5')
    if os.path.exists(weights_path):
        model.load_weights(weights_path, by_name=True)
        print(f"Loaded weights: {weights_path}")
    else:
        print(f"No optional pretrained weights found at {weights_path}; proceeding with random initialization.")

    # Optimizer and loss
    adam = tf.keras.optimizers.legacy.Adam(learning_rate=0.001, beta_1=0.9, beta_2=0.999, epsilon=1e-08)
    ssd_loss = SSDLoss(neg_pos_ratio=3, alpha=1.0)
    model.compile(optimizer=adam, loss=ssd_loss.compute_loss)

    # Data setup
    images_dir = os.path.join(base_dir, 'datasets', 'self_driving_datasets')
    train_labels_filename = os.path.join(images_dir, 'labels_train.csv')
    val_labels_filename = os.path.join(images_dir, 'labels_val.csv')

    for p in [images_dir, train_labels_filename, val_labels_filename]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Required path not found: {p}")

    train_dataset = DataGenerator(load_images_into_memory=False, hdf5_dataset_path=None)
    val_dataset = DataGenerator(load_images_into_memory=False, hdf5_dataset_path=None)

    train_dataset.parse_csv(images_dir=images_dir,
                            labels_filename=train_labels_filename,
                            input_format=['image_name', 'xmin', 'xmax', 'ymin', 'ymax', 'class_id'],
                            include_classes='all')

    val_dataset.parse_csv(images_dir=images_dir,
                          labels_filename=val_labels_filename,
                          input_format=['image_name', 'xmin', 'xmax', 'ymin', 'ymax', 'class_id'],
                          include_classes='all')

    # Optional: create HDF5 datasets for faster IO
    train_h5_path = os.path.join(base_dir, 'dataset_traffic_train.h5')
    val_h5_path = os.path.join(base_dir, 'dataset_traffic_val.h5')

    train_dataset.create_hdf5_dataset(file_path=train_h5_path,
                                      resize=False,
                                      variable_image_size=True,
                                      verbose=True)
    val_dataset.create_hdf5_dataset(file_path=val_h5_path,
                                    resize=False,
                                    variable_image_size=True,
                                    verbose=True)

    train_dataset_size = train_dataset.get_dataset_size()
    val_dataset_size = val_dataset.get_dataset_size()
    print(f"Number of images in the training dataset:\t{train_dataset_size:>6}")
    print(f"Number of images in the validation dataset:\t{val_dataset_size:>6}")

    batch_size = 16

    data_augmentation_chain = DataAugmentationConstantInputSize(
        random_brightness=(-48, 48, 0.5),
        random_contrast=(0.5, 1.8, 0.5),
        random_saturation=(0.5, 1.8, 0.5),
        random_hue=(18, 0.5),
        random_flip=0.5,
        random_translate=((0.03, 0.5), (0.03, 0.5), 0.5),
        random_scale=(0.5, 2.0, 0.5),
        n_trials_max=3,
        clip_boxes=True,
        overlap_criterion='area',
        bounds_box_filter=(0.3, 1.0),
        bounds_validator=(0.5, 1.0),
        n_boxes_min=1,
        background=(0, 0, 0)
    )

    predictor_sizes = [
        model.get_layer('classes4').output_shape[1:3],
        model.get_layer('classes5').output_shape[1:3],
        model.get_layer('classes6').output_shape[1:3],
        model.get_layer('classes7').output_shape[1:3],
    ]

    ssd_input_encoder = SSDInputEncoder(img_height=img_height,
                                        img_width=img_width,
                                        n_classes=n_classes,
                                        predictor_sizes=predictor_sizes,
                                        scales=scales,
                                        aspect_ratios_global=aspect_ratios,
                                        two_boxes_for_ar1=two_boxes_for_ar1,
                                        steps=steps,
                                        offsets=offsets,
                                        clip_boxes=clip_boxes,
                                        variances=variances,
                                        matching_type='multi',
                                        pos_iou_threshold=0.5,
                                        neg_iou_limit=0.3,
                                        normalize_coords=normalize_coords)

    train_generator = train_dataset.generate(batch_size=batch_size,
                                             shuffle=True,
                                             transformations=[data_augmentation_chain],
                                             label_encoder=ssd_input_encoder,
                                             returns={'processed_images', 'encoded_labels'},
                                             keep_images_without_gt=False)

    val_generator = val_dataset.generate(batch_size=batch_size,
                                         shuffle=False,
                                         transformations=[],
                                         label_encoder=ssd_input_encoder,
                                         returns={'processed_images', 'encoded_labels'},
                                         keep_images_without_gt=False)

    # Callbacks
    checkpoint_path = os.path.join(base_dir, 'ssd7_epoch-{epoch:02d}_loss-{loss:.4f}_val_loss-{val_loss:.4f}.h5')
    model_checkpoint = tf.keras.callbacks.ModelCheckpoint(filepath=checkpoint_path,
                                                          monitor='val_loss',
                                                          verbose=1,
                                                          save_best_only=True,
                                                          save_weights_only=False,
                                                          mode='auto')

    csv_logger = tf.keras.callbacks.CSVLogger(filename=os.path.join(base_dir, 'ssd7_training_log.csv'),
                                              separator=',',
                                              append=True)

    early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_loss',
                                                      min_delta=0.0,
                                                      patience=10,
                                                      verbose=1)

    reduce_learning_rate = tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss',
                                                                factor=0.2,
                                                                patience=8,
                                                                verbose=1,
                                                                min_delta=0.001,
                                                                cooldown=0,
                                                                min_lr=1e-5)

    callbacks = [model_checkpoint, csv_logger, early_stopping, reduce_learning_rate]

    initial_epoch = 0
    final_epoch = 20
    steps_per_epoch = 1000

    history = model.fit(train_generator,
                        steps_per_epoch=steps_per_epoch,
                        epochs=final_epoch,
                        callbacks=callbacks,
                        validation_data=val_generator,
                        validation_steps=ceil(val_dataset_size / batch_size),
                        initial_epoch=initial_epoch)

    print('Training complete')


if __name__ == '__main__':
    main()
