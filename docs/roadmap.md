# Roadmap

This page is for people who want to know what PoseR cannot do yet. These are ideas, not promises, and there are no dates.
The ones that matter most come first.

## High priority

- **Start a training from an existing decoder.** Take what a decoder learned from one species and go on with another. Today
  `poser train` and the **Train** panel always start from zero.
- **Leave out uncertain predictions.** Choose how sure the decoder has to be, and mark all other frames as uncertain. Today every
  frame gets a label.
- **Show the predicted behaviour on the video.** Today it is shown in the **Ethogram** panel and saved to files.
- **Find the detection settings from an example.** Mark one bout by hand, and let PoseR choose the settings that find similar
  ones. Keep these settings for each recording in the session.
- **Work with several animals at once.** Give each animal its own colour, and detect the bouts of all animals with one click.
  Today the **Analysis** panel works on one animal at a time.

## Medium priority

- **A report.** One PDF or web page with the bouts of each animal, the scores of the decoder and the paths.
- **Help while labelling.** After some labels, train a first decoder in the background and offer its labels to accept or
  refuse. Today you can train a decoder yourself and use **Label bouts from predictions** in the **Annotation** panel.
- **Export to NWB or BIDS**, two standard formats for sharing data from neuroscience.
- **Follow trainings with Weights & Biases or MLflow**, switched on with one line in the config.
- **Draw a skeleton in napari**, to check your own skeleton before a training.

## Lower priority

- **Label a video while it plays**, from the frames to the behaviour.
- **Preview the random changes** that training makes to the clips, such as turning and scaling.
- **Cross-validation.** Train several times, each time with another part of the data for testing, and report the average score.
- **Save the timeline of the Ethogram panel** as a picture, with one row per animal.
- **Choose the graphics card** in the **Inference** panel.
- **Show the progress** while a long video opens.
- **A server** that other programs can ask for predictions over the network.

Do you need one of these, or something else? [Open an issue](https://github.com/pnm4sfix/PoseR/issues).
