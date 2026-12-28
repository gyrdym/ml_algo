import 'package:json_annotation/json_annotation.dart';
import 'package:ml_algo/src/common/constants/common_json_keys.dart';
import 'package:ml_algo/src/common/json_converter/distance_type_json_converter.dart';
import 'package:ml_algo/src/common/serializable/serializable_mixin.dart';
import 'package:ml_algo/src/knn_solver/knn_solver.dart';
import 'package:ml_algo/src/knn_solver/knn_solver_constants.dart';
import 'package:ml_algo/src/knn_solver/knn_solver_json_keys.dart';
import 'package:ml_algo/src/knn_solver/neigbour.dart';
import 'package:ml_linalg/distance.dart';
import 'package:ml_linalg/matrix.dart';
import 'package:ml_linalg/vector.dart';
import 'package:quiver/iterables.dart';

part 'knn_solver_impl.g.dart';

@JsonSerializable()
@DistanceTypeJsonConverter()
class KnnSolverImpl with SerializableMixin implements KnnSolver {
  KnnSolverImpl(
    this.trainFeatures,
    this.trainOutcomes,
    this.k,
    this.distanceType,
    this.standardize, {
    this.schemaVersion = knnSolverJsonSchemaVersion,
  }) {
    if (!trainFeatures.hasData) {
      throw Exception('Empty features matrix provided');
    }

    if (!trainOutcomes.hasData) {
      throw Exception('Empty outcomes matrix provided');
    }

    if (trainOutcomes.columnCount > 1) {
      throw Exception('Invalid outcome matrix: it is expected to be a column '
          'vector, but a matrix of ${trainOutcomes.columnCount} colums is '
          'given');
    }

    if (trainFeatures.rowCount != trainOutcomes.rowCount) {
      throw Exception('Number of feature records and number of associated '
          'outcomes must be equal');
    }

    if (k <= 0 || k > trainFeatures.rowCount) {
      throw RangeError.value(
          k,
          'Parameter k should be within the range '
          '1..${trainFeatures.rowCount} (both inclusive)');
    }
  }

  factory KnnSolverImpl.fromJson(Map<String, dynamic> json) =>
      _$KnnSolverImplFromJson(json);

  @override
  Map<String, dynamic> toJson() => _$KnnSolverImplToJson(this);

  @JsonKey(name: knnSolverTrainFeaturesJsonKey)
  final Matrix trainFeatures;

  @JsonKey(name: knnSolverTrainOutcomesJsonKey)
  final Matrix trainOutcomes;

  @override
  @JsonKey(name: knnSolverKJsonKey)
  final int k;

  @override
  @JsonKey(name: knnSolverDistanceTypeJsonKey)
  final Distance distanceType;

  @JsonKey(name: knnSolverStandardizeJsonKey)
  final bool standardize;

  @override
  @JsonKey(name: jsonSchemaVersionJsonKey)
  final int? schemaVersion;

  @override
  Iterable<Iterable<Neighbour<Vector>>> findKNeighbours(Matrix features) {
    if (!features.hasData) {
      throw Exception('No features provided');
    }

    if (features.columnCount != trainFeatures.columnCount) {
      throw Exception('Invalid feature matrix: expected columns number: '
          '${trainFeatures.columnCount}, given: '
          '${features.columnCount}');
    }

    final allNeighbours = zip([trainFeatures.rows, trainOutcomes.rows]);
    final firstKNeighbours = allNeighbours.take(k);
    final restNeighbours = allNeighbours.skip(k);

    return features.rows.map((observation) {
      Neighbour<Vector> toNeighbour(List<Vector> pair) => Neighbour(
            pair.first.distanceTo(observation, distance: distanceType),
            pair.last,
          );

      final sortedKNeighbors = firstKNeighbours
          .map(toNeighbour)
          .toList(growable: false)
        ..sort((a, b) => a.distance.compareTo(b.distance));

      restNeighbours.forEach((pair) {
        final newKNeighbour = toNeighbour(pair);
        final newNeighbourIdx = sortedKNeighbors.indexWhere(
            (neighbour) => newKNeighbour.distance < neighbour.distance);
        if (newNeighbourIdx != -1) {
          sortedKNeighbors.setRange(
              newNeighbourIdx + 1, k, sortedKNeighbors, newNeighbourIdx);
          sortedKNeighbors[newNeighbourIdx] = newKNeighbour;
        }
      });

      final distanceOfLast = sortedKNeighbors.last.distance;
      if (standardize && distanceOfLast != 0) {
        return sortedKNeighbors.map((neighbour) =>
            Neighbour(neighbour.distance / distanceOfLast, neighbour.label));
      }

      return sortedKNeighbors;
    });
  }
}
